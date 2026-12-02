"""
FreeSurfer recon-all for M/EEG head modelling.

Runs FreeSurfer's cortical reconstruction (recon-all) on one T1-weighted MRI and
checks that the result contains everything the MNE source-modelling apps need
(BEM, coregistration, source space, forward model, label time courses).

Inputs:
    - t1: Path to a T1-weighted NIfTI (or MGZ) volume
    - hires: Pass -hires to recon-all (sub-millimetre surfaces; much slower)
    - notal_check: Pass -notal-check (skip the Talairach alignment failure check)
    - cw256: Pass -cw256 (for volumes with a field of view larger than 256 mm)
    - n_threads: Threads for recon-all (default: the CPUs allocated to the job)
    - expert: Optional recon-all expert options (one "command options" per line)

Outputs:
    - out_dir/output/: the FreeSurfer subject directory (datatype neuro/freesurfer)
    - out_figs/{coronal,axial,sagittal}.png: white and pial surfaces on the T1
    - out_report/report.html: MNE Report with parameters, QC figures and log excerpt
    - product.json: input summary, warnings, timing and the QC figures
"""

# Copyright (c) 2026 brainlife.io
#
# This app runs FreeSurfer recon-all so that MEG/EEG source-modelling apps have a
# subject directory to work from.
#
# Author: Maximilien Chaumon (https://github.com/dnacombo)

import sys
import os
import re
import html
import shutil
import subprocess
import time
from collections import deque
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'brainlife_utils'))

# Standard imports
import mne
import nibabel as nib
import matplotlib.pyplot as plt

# Import shared utilities
from brainlife_utils import (
    load_config,
    require_config_keys,
    setup_matplotlib_backend,
    ensure_output_dirs,
    create_product_json,
    add_info_to_product,
    add_image_to_product,
)

# Set up matplotlib for headless execution
setup_matplotlib_backend()
mne.set_log_level('WARNING')

# The neuro/freesurfer datatype requires the subject directory to be called "output".
SUBJECT = 'output'
SUBJECTS_DIR = os.path.abspath('out_dir')
SUBJECT_DIR = os.path.join(SUBJECTS_DIR, SUBJECT)
LOG_PATH = os.path.join(SUBJECT_DIR, 'scripts', 'recon-all.log')
DONE_PATH = os.path.join(SUBJECT_DIR, 'scripts', 'recon-all.done')
EXPERT_PATH = os.path.abspath('expert.opts')

# What the MNE source-modelling apps read from a FreeSurfer subject.
REQUIRED_FILES = (
    ['mri/orig.mgz', 'mri/T1.mgz', 'mri/brain.mgz', 'mri/brainmask.mgz',
     'mri/aseg.mgz', 'mri/aparc+aseg.mgz', 'mri/transforms/talairach.xfm']
    + [f'surf/{hemi}.{surf}' for hemi in ('lh', 'rh')
       for surf in ('white', 'pial', 'inflated', 'sphere', 'sphere.reg')]
    + [f'label/{hemi}.aparc.annot' for hemi in ('lh', 'rh')]
)
MAX_FIGURES_BASE64 = 600_000   # keep product.json well under its 1 MB limit
QC_ORIENTATIONS = ('coronal', 'axial', 'sagittal')

product_items = []


def _fail(*messages):
    """Record each message as an error item in product.json and exit cleanly."""
    for message in messages:
        print(f"ERROR: {message}", flush=True)
        add_info_to_product(product_items, message, 'error')
    create_product_json(product_items)
    sys.exit(1)


def _config_bool(key):
    """Read an optional boolean config key (missing or blank means False)."""
    value = config.get(key)
    if value is None:
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, str) and value.strip().lower() in ('true', 'false'):
        return value.strip().lower() == 'true'
    _fail(f"Config parameter '{key}' must be true or false (got {value!r}).")


def _duration(seconds):
    hours, rest = divmod(int(round(seconds)), 3600)
    minutes, secs = divmod(rest, 60)
    return f"{hours} h {minutes:02d} min" if hours else f"{minutes} min {secs:02d} s"


def _tail(path, n_lines):
    """Last n_lines of a text file ([] if it does not exist)."""
    try:
        with open(path, 'rb') as f:
            f.seek(0, os.SEEK_END)
            f.seek(max(0, f.tell() - 200_000))
            return f.read().decode(errors='replace').splitlines()[-n_lines:]
    except OSError:
        return []


# Ensure output directories exist
ensure_output_dirs('out_dir', 'out_figs', 'out_report')

# Load configuration
config = load_config()
require_config_keys(config, ['t1'])

# --- Validate parameters -------------------------------------------------------
hires = _config_bool('hires')
notal_check = _config_bool('notal_check')
cw256 = _config_bool('cw256')

t1 = config['t1']
if not isinstance(t1, str) or not t1.strip():
    _fail(f"Config parameter 't1' must be the path to a T1-weighted image (got {t1!r}).")
t1 = os.path.abspath(t1)
if not os.path.isfile(t1):
    _fail(f"T1 image not found: {t1}")
if not re.search(r'\.(nii|nii\.gz|mgz|mgh)$', t1, re.IGNORECASE):
    _fail(f"T1 image must be a .nii, .nii.gz, .mgz or .mgh file (got {os.path.basename(t1)}).")

try:
    t1_header = nib.load(t1).header   # reads the header only, not the voxel data
    t1_shape = tuple(int(s) for s in t1_header.get_data_shape())
    t1_zooms = tuple(float(z) for z in t1_header.get_zooms()[:3])
except Exception as exc:
    _fail(f"Could not read the T1 image {os.path.basename(t1)}: {exc}")
if len(t1_shape) == 4 and t1_shape[3] == 1:
    t1_shape = t1_shape[:3]
if len(t1_shape) != 3 or len(t1_zooms) != 3:
    _fail(f"The T1 image must be a single 3D volume (got shape {t1_shape}).")
t1_fov = tuple(s * z for s, z in zip(t1_shape, t1_zooms))

n_threads = config.get('n_threads')
available_cpus = len(os.sched_getaffinity(0)) if hasattr(os, 'sched_getaffinity') else (os.cpu_count() or 1)
if n_threads is None:
    try:
        n_threads = int(os.environ.get('SLURM_CPUS_PER_TASK', ''))
    except ValueError:
        n_threads = available_cpus
else:
    if isinstance(n_threads, bool) or not isinstance(n_threads, (int, str)) or not str(n_threads).strip().isdigit():
        _fail(f"Config parameter 'n_threads' must be a positive integer (got {n_threads!r}).")
    n_threads = int(n_threads)
if not 1 <= n_threads <= 256:
    _fail(f"Config parameter 'n_threads' must be between 1 and 256 (got {n_threads}).")

expert = config.get('expert')
expert_lines = []
if expert is not None:
    if not isinstance(expert, str):
        _fail(f"Config parameter 'expert' must be text (got {type(expert).__name__}).")
    expert_lines = [line.strip() for line in expert.splitlines()
                    if line.strip() and not line.strip().startswith('#')]
    unsafe = [line for line in expert_lines if re.search(r'[;&|`$<>(){}\\]', line)]
    if unsafe:
        _fail("Expert options must be plain 'command options' lines without shell "
              f"characters (; & | ` $ < > ( ) {{ }} \\). Offending line: {unsafe[0]!r}")

# --- Summarise the input and warn about likely problems ------------------------
add_info_to_product(
    product_items,
    f"T1 {os.path.basename(t1)}: matrix {' x '.join(map(str, t1_shape))}, "
    f"voxel size {' x '.join(f'{z:.2f}' for z in t1_zooms)} mm, "
    f"field of view {' x '.join(f'{f:.0f}' for f in t1_fov)} mm.", 'info')
if min(t1_zooms) < 0.95 and not hires:
    add_info_to_product(
        product_items,
        "The T1 has voxels finer than 1 mm: recon-all resamples it to 1 mm, which is plenty "
        "for M/EEG head models. Set 'hires' only if you need sub-millimetre surfaces "
        "(it makes recon-all much slower).", 'info')
if hires and min(t1_zooms) >= 1.0:
    add_info_to_product(
        product_items,
        "'hires' is set but the T1 voxels are 1 mm or larger; it only slows recon-all down.", 'warning')
if max(t1_fov) > 256 and not cw256:
    add_info_to_product(
        product_items,
        f"The T1 field of view ({max(t1_fov):.0f} mm) exceeds 256 mm. If recon-all stops while "
        "conforming the volume, rerun with 'cw256' set.", 'warning')
if n_threads > available_cpus:
    add_info_to_product(
        product_items,
        f"n_threads={n_threads} exceeds the {available_cpus} CPU(s) available to this job.", 'warning')

# --- FreeSurfer environment ----------------------------------------------------
fs_home = os.environ.get('FREESURFER_HOME', '/opt/freesurfer')
license_file = next(
    (c for c in (os.environ.get('FS_LICENSE'), os.path.join(fs_home, 'license.txt'),
                 os.path.join(fs_home, '.license'))
     if c and os.path.isfile(c) and os.access(c, os.R_OK) and os.path.getsize(c) > 0), None)
if license_file is None:
    _fail("FreeSurfer license not found. Provide FS_LICENSE (path) or FREESURFER_LICENSE (text) "
          f"in the compute resource environment, or place license.txt in {fs_home}.")

env = os.environ.copy()
setup_script = os.path.join(fs_home, 'SetUpFreeSurfer.sh')
if os.path.isfile(setup_script):
    # Same environment as `source SetUpFreeSurfer.sh` (MNI tools, Perl libraries, ...).
    probe = subprocess.run(['bash', '-c', 'source "$1" >/dev/null 2>&1; env -0', 'bash', setup_script],
                           env=env, capture_output=True)
    if probe.returncode == 0:
        env = {k: v for k, _, v in (item.partition('=') for item in probe.stdout.decode(errors='replace').split('\0'))
               if k and not k.startswith('BASH_FUNC')}
env.update({'FREESURFER_HOME': fs_home, 'FS_LICENSE': license_file,
            'SUBJECTS_DIR': SUBJECTS_DIR, 'OMP_NUM_THREADS': str(n_threads)})

if shutil.which('recon-all', path=env.get('PATH')) is None:
    _fail(f"recon-all not found on PATH. Run this app in the FreeSurfer image "
          f"(brainlifemeeg/mne-freesurfer); FREESURFER_HOME={fs_home}.")

try:
    with open(os.path.join(fs_home, 'build-stamp.txt')) as f:
        fs_version = f.read().strip()
except OSError:
    fs_version = 'unknown'

# --- Run recon-all ---------------------------------------------------------------
if os.path.isfile(DONE_PATH):
    run_mode = 'complete'
elif os.path.isfile(os.path.join(SUBJECT_DIR, 'mri', 'orig', '001.mgz')):
    run_mode = 'resume'
else:
    run_mode = 'fresh'
    shutil.rmtree(SUBJECT_DIR, ignore_errors=True)   # leftovers of an interrupted import

command = None
elapsed = 0.0
if run_mode == 'complete':
    add_info_to_product(product_items, "recon-all had already finished in out_dir/output; "
                        "skipping it and re-running the checks and figures.", 'info')
else:
    command = ['recon-all', '-s', SUBJECT]
    if run_mode == 'fresh':
        command += ['-i', t1]
    else:
        # A previous attempt in this working directory was interrupted: continue it.
        # recon-all refuses to start while its IsRunning.* lock files exist.
        scripts_dir = os.path.join(SUBJECT_DIR, 'scripts')
        for name in os.listdir(scripts_dir) if os.path.isdir(scripts_dir) else []:
            if name.startswith('IsRunning'):
                os.remove(os.path.join(scripts_dir, name))
        add_info_to_product(product_items, "Found an unfinished recon-all in out_dir/output: "
                            "resuming it.", 'info')
    command += ['-all', '-parallel', '-openmp', str(n_threads)]
    if hires:
        command.append('-hires')
    if notal_check:
        command.append('-notal-check')
    if cw256:
        command.append('-cw256')
    if expert_lines:
        with open(EXPERT_PATH, 'w') as f:
            f.write('\n'.join(expert_lines) + '\n')
        command += ['-expert', EXPERT_PATH]

    print(f"Running: {' '.join(command)}", flush=True)
    start = time.time()
    output_tail = deque(maxlen=60)
    last_step = None
    with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, errors='replace', bufsize=1) as proc:
        for line in proc.stdout:
            print(line, end='', flush=True)
            output_tail.append(line.rstrip())
            if '#@#' in line:
                last_step = line.strip()
    elapsed = time.time() - start

    if proc.returncode != 0:
        blob = '\n'.join(output_tail).lower()
        errors = [f"recon-all failed with exit code {proc.returncode}"
                  + (f" during: {last_step}" if last_step else "") + "."]
        if proc.returncode in (137, -9) or 'out of memory' in blob or 'killed' in blob:
            errors.append("The job was probably killed for lack of memory; recon-all needs about "
                          "10 GB with several threads. Lower n_threads or request more memory.")
        if 'talairach' in blob and 'fail' in blob and not notal_check:
            errors.append("The Talairach alignment check failed. If the T1 is well oriented, "
                          "rerun with 'notal_check' set.")
        if 'license' in blob:
            errors.append("FreeSurfer reported a license problem; check the compute resource's "
                          "FS_LICENSE / FREESURFER_LICENSE.")
        if 'fov' in blob and not cw256:
            errors.append("recon-all mentioned the field of view; for volumes larger than 256 mm "
                          "try 'cw256'.")
        errors.append("Last recon-all output:\n" + '\n'.join(list(output_tail)[-15:]))
        _fail(*errors)

# --- Check that the subject directory is complete --------------------------------
missing = [p for p in REQUIRED_FILES
           if not os.path.isfile(os.path.join(SUBJECT_DIR, p)) or os.path.getsize(os.path.join(SUBJECT_DIR, p)) == 0]
if missing:
    _fail(f"recon-all ended but {len(missing)} expected file(s) are missing or empty in out_dir/output: "
          + ', '.join(missing[:12]) + (' ...' if len(missing) > 12 else ''))
if not os.path.isfile(DONE_PATH) or not any('finished without error' in l for l in _tail(LOG_PATH, 30)):
    _fail("recon-all did not report 'finished without error' in scripts/recon-all.log.")
try:
    for hemi in ('lh', 'rh'):
        vertices, _faces = nib.freesurfer.read_geometry(os.path.join(SUBJECT_DIR, 'surf', f'{hemi}.white'))
        if len(vertices) < 3:
            raise ValueError(f"{hemi}.white has no vertices")
    nib.load(os.path.join(SUBJECT_DIR, 'mri', 'T1.mgz')).header.get_data_shape()
except Exception as exc:
    _fail(f"The recon-all output could not be read back: {exc}")

if command is not None:
    add_info_to_product(product_items, f"Command: {' '.join(command)}", 'info')
add_info_to_product(product_items, f"FreeSurfer {fs_version}; {n_threads} thread(s).", 'info')
if command is not None:
    add_info_to_product(product_items, f"recon-all finished without error in {_duration(elapsed)}.", 'success')

# --- QC figures: white and pial surfaces over the T1 ---------------------------------
qc_figures = []
try:
    os.makedirs(os.path.join(SUBJECT_DIR, 'bem'), exist_ok=True)   # plot_bem requires it; make-bem fills it
    for orientation in QC_ORIENTATIONS:
        fig = mne.viz.plot_bem(subject=SUBJECT, subjects_dir=SUBJECTS_DIR, orientation=orientation,
                               brain_surfaces=('white', 'pial'), show=False)
        figure_path = os.path.join('out_figs', f'{orientation}.png')
        fig.savefig(figure_path, dpi=60)
        plt.close(fig)
        qc_figures.append((orientation, figure_path))
except Exception as exc:
    add_info_to_product(product_items, f"QC figures could not be generated: {exc}", 'warning')

embedded = 0
for orientation, figure_path in qc_figures:
    embedded += os.path.getsize(figure_path) * 4 // 3
    if embedded > MAX_FIGURES_BASE64:
        add_info_to_product(product_items, "Further QC figures are in out_figs/ and out_report/report.html "
                            "(product.json size limit).", 'info')
        break
    add_image_to_product(product_items, f"White and pial surfaces on the T1 ({orientation})",
                         filepath=figure_path)

# --- Report ------------------------------------------------------------------------
try:
    report = mne.Report(title='FreeSurfer recon-all', verbose=False)
    rows = [('Input T1', os.path.basename(t1)),
            ('Matrix / voxel size / field of view',
             f"{' x '.join(map(str, t1_shape))} / {' x '.join(f'{z:.2f}' for z in t1_zooms)} mm / "
             f"{' x '.join(f'{f:.0f}' for f in t1_fov)} mm"),
            ('hires / notal_check / cw256', f"{hires} / {notal_check} / {cw256}"),
            ('Threads', str(n_threads)),
            ('FreeSurfer', fs_version),
            ('recon-all', f"finished in {_duration(elapsed)}" if command is not None else 'already finished'),
            ('Command', ' '.join(command) if command is not None else '-')]
    table = ''.join(f"<tr><th style='text-align:left;padding-right:1em'>{html.escape(k)}</th>"
                    f"<td>{html.escape(v)}</td></tr>" for k, v in rows)
    report.add_html(f"<table>{table}</table>", title='Parameters')
    for orientation, figure_path in qc_figures:
        report.add_image(figure_path, title=f"White and pial surfaces ({orientation})",
                         caption='Surfaces from recon-all drawn on the T1; check that they follow '
                                 'the grey/white and pial boundaries.')
    report.add_html(f"<pre>{html.escape(chr(10).join(_tail(LOG_PATH, 30)))}</pre>",
                    title='End of scripts/recon-all.log')
    report.save(os.path.join('out_report', 'report.html'), overwrite=True, open_browser=False)
except Exception as exc:
    add_info_to_product(product_items, f"The HTML report could not be generated: {exc}", 'warning')

# Create product.json
create_product_json(product_items)
