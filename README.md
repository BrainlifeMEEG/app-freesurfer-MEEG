# FreeSurfer recon-all for M/EEG Head Models

[![Run on Brainlife.io](https://img.shields.io/badge/Brainlife-app--freesurfer--MEEG-blue.svg)](https://brainlife.io/app/6b0fff2621afaf055e019969)

## Description

Runs FreeSurfer's cortical reconstruction (`recon-all`) on a T1-weighted MRI and produces the FreeSurfer subject directory that MEG/EEG source modelling is built on: skull-stripped brain, white and pial cortical surfaces, inflated and spherical surfaces, the automatic subcortical segmentation (`aseg`) and the Desikan-Killiany cortical parcellation (`aparc`). These are the files MNE-Python uses for the BEM model, the MRI-to-head coregistration, the cortical source space, and for labelling source estimates (see the [MNE FreeSurfer background tutorial](https://mne.tools/stable/auto_tutorials/forward/10_background_freesurfer.html)).

The app wraps `recon-all -all -parallel -openmp N` with the few options that matter for M/EEG, validates the input and the configuration before the (long) run starts, resumes an interrupted run found in its working directory, and checks afterwards that every file the downstream MNE apps read is present and readable. It then draws the white and pial surfaces over the T1 (`mne.viz.plot_bem`) so a bad reconstruction is visible at a glance.

The app generates:
- the FreeSurfer subject directory (datatype `neuro/freesurfer`), named `output`
- coronal, axial and sagittal quality-control figures with the white and pial surfaces on the T1
- an MNE Report with the parameters, the figures and the end of the `recon-all` log
- a `product.json` with the input summary, warnings, timing and the figures

It does not build the BEM surfaces or the scalp surface: the `make-bem` and `coreg` apps create them from this output.

## Inputs

- **`t1`** (`neuro/anat/t1w`): T1-weighted anatomical MRI, one 3D volume as `.nii.gz` (`.nii`, `.mgz` and `.mgh` also work locally) (required)

## Outputs

- **`out_dir/output/`** (`neuro/freesurfer`): FreeSurfer subject directory (`mri/`, `surf/`, `label/`, `stats/`, `scripts/`, ...). The subject is always named `output`, as the datatype requires, so downstream apps use `out_dir/output` as `SUBJECTS_DIR/subject`
- **`out_figs/coronal.png`**, **`out_figs/axial.png`**, **`out_figs/sagittal.png`**: white and pial surfaces on the T1 (12 slices each)
- **`out_report/report.html`**: MNE Report with parameters, figures and the end of `scripts/recon-all.log`
- **`product.json`**: input summary (matrix, voxel size, field of view), warnings, FreeSurfer version, command line, run time and the figures

## Configuration Parameters

| key | type | default | description |
|---|---|---|---|
| `t1` | string (path) | none (required) | T1-weighted image. On brainlife.io this is filled in from the selected dataset |
| `hires` | boolean | `false` | Pass `-hires` to `recon-all` for sub-millimetre surfaces. Leave it off for M/EEG: voxels finer than 1 mm are resampled to 1 mm, which is plenty for head models, and `hires` makes the run much longer |
| `notal_check` | boolean | `false` | Pass `-notal-check`, which skips FreeSurfer's automatic detection of a failed Talairach alignment. Use it only when `recon-all` stops with "Talairach failed" on an image that is correctly oriented |
| `cw256` | boolean | `false` | Pass `-cw256`, which conforms the volume to 256^3. Needed for images with a field of view larger than 256 mm (typical of full-head or neck-inclusive acquisitions); the app warns when the field of view exceeds 256 mm |
| `n_threads` | integer \| null | `null` | Threads for `recon-all` (`-parallel -openmp N`). `null` uses the CPUs allocated to the job (`SLURM_CPUS_PER_TASK`, 8 on brainlife.io) |
| `expert` | string \| null | `null` | Advanced. [recon-all expert options](https://surfer.nmr.mgh.harvard.edu/fswiki/recon-all#ExpertOptionsFile), one `command options` per line (for example `mris_inflate -n 15`). Lines may not contain shell metacharacters (semicolon, ampersand, pipe, backtick, dollar sign, angle brackets, parentheses, braces, backslash) |

A blank value on brainlife.io is treated as the default.

## Usage

### Running on Brainlife.io

1. Select a T1-weighted dataset (`neuro/anat/t1w`).
2. Select the "FreeSurfer recon-all for M/EEG Head Models" app.
3. Keep the defaults, unless the warnings below apply to your image.
4. Submit the task. `recon-all` takes several hours; follow it in the task log, where the `#@#` lines name the step being run.
5. Open the figures in the task output and check that the green contours follow the grey/white and pial boundaries.
6. Use the output `neuro/freesurfer` dataset as the `freesurfer` input of `make-bem`, `coreg`, `source-space` and the other source modelling apps.

### Local Testing

```bash
# Edit config.json (t1 = path to a T1 image), then run inside the FreeSurfer image.
# FreeSurfer needs a license file (free, https://surfer.nmr.mgh.harvard.edu/registration.html):
# bind it where FreeSurfer looks for it.
singularity exec \
  -B /path/to/license.txt:/opt/freesurfer/license.txt \
  --env FS_LICENSE=/opt/freesurfer/license.txt \
  docker://brainlifemeeg/mne-freesurfer:1.12.1-7.4.1-r1 \
  python3 -u main.py

# Tests (synthetic data and a stand-in recon-all; no FreeSurfer or license needed)
python3 -m pytest tests
```

## Technical Details

- **Image**: `docker://brainlifemeeg/mne-freesurfer:1.12.1-7.4.1-r1` (FreeSurfer 7.4.1 and MNE-Python 1.12.1, see `docker-mne-freesurfer/` in the app suite).
- **Resources** requested by `main`: 8 CPUs, 16 GB of memory, 24 h. `recon-all` needs roughly 10 GB with several threads; a run killed for lack of memory is reported as such.
- **License**: `main` copies the license from the compute resource (`FS_LICENSE` file or `FREESURFER_LICENSE` text) into the job, binds it into the container, and deletes the copy at the end. Job tracing is switched off while it is handled so the license text never appears in the log.
- **Resuming**: if the working directory already holds an unfinished `out_dir/output` (an interrupted run), `recon-all` continues from where it stopped (leftover `IsRunning.*` lock files are removed first). If the run had already finished, `recon-all` is skipped and only the checks and figures are redone. A job killed by its time limit normally restarts in a fresh directory.
- **Checks after the run**: `recon-all` must report "finished without error", and `mri/{orig,T1,brain,brainmask,aseg,aparc+aseg}.mgz`, `mri/transforms/talairach.xfm`, `surf/{lh,rh}.{white,pial,inflated,sphere,sphere.reg}` and `label/{lh,rh}.aparc.annot` must exist and be readable. A missing file ends the app with an error in `product.json`.
- **Failures**: the error in `product.json` gives the exit code, the `recon-all` step that was running, hints for the usual causes (memory, Talairach check, license, field of view) and the last lines of output.
- **Output size**: a complete subject directory is a few hundred MB.

## Limitations

- One T1-weighted image per run. Additional T2/FLAIR images (`-T2pial`) and multiple T1 averaging are not exposed.
- The hippocampal-subfield, thalamic-nuclei and brainstem segmentations, and `qatools`, are not available: they need the MATLAB Runtime, which is not part of the lean FreeSurfer image.
- Only the Desikan-Killiany parcellation is guaranteed here; others (`aparc.a2009s`, DKT) are produced by `recon-all` but not checked.
- The surfaces come from an automatic pipeline. Inspect them (figures and report) before building a head model, especially for images with poor contrast, strong bias fields or neck/shoulder signal.

## Pipeline Position

T1-weighted MRI -> **this app** -> `make-bem` (BEM surfaces and solution) -> `coreg` (MRI/head coregistration) -> `source-space` -> `forward` -> `inverse-operator` -> `source-estimate` / `label-timecourse`.

## Authors

- Maximilien Chaumon (https://github.com/dnacombo)

## Citations

We kindly ask that you cite the following articles when publishing papers and code using this app:

Hayashi, S., Caron, B.A., Heinsfeld, A.S. et al. brainlife.io: a decentralized and open-source cloud platform to support neuroscience research. Nat Methods 21, 809–813 (2024). https://doi.org/10.1038/s41592-024-02237-2

Gramfort, A. et al. MEG and EEG data analysis with MNE-Python. Front. Neurosci. 7, 267 (2013). https://doi.org/10.3389/fnins.2013.00267

Fischl, B. FreeSurfer. NeuroImage 62, 774–781 (2012). https://doi.org/10.1016/j.neuroimage.2012.01.021

Dale, A.M., Fischl, B., Sereno, M.I. Cortical surface-based analysis. I. Segmentation and surface reconstruction. NeuroImage 9, 179–194 (1999). https://doi.org/10.1006/nimg.1998.0395

Fischl, B., Sereno, M.I., Dale, A.M. Cortical surface-based analysis. II: Inflation, flattening, and a surface-based coordinate system. NeuroImage 9, 195–207 (1999). https://doi.org/10.1006/nimg.1998.0396

## Funding Acknowledgement

brainlife.io is publicly funded and for the sustainability of the project we kindly ask that you acknowledge the following funding sources:

[![NSF-BCS-1734853](https://img.shields.io/badge/NSF_BCS-1734853-blue.svg)](https://nsf.gov/awardsearch/showAward?AWD_ID=1734853)
[![NSF-BCS-1636893](https://img.shields.io/badge/NSF_BCS-1636893-blue.svg)](https://nsf.gov/awardsearch/showAward?AWD_ID=1636893)
[![NSF-ACI-1916518](https://img.shields.io/badge/NSF_ACI-1916518-blue.svg)](https://nsf.gov/awardsearch/showAward?AWD_ID=1916518)
[![NSF-IIS-1912270](https://img.shields.io/badge/NSF_IIS-1912270-blue.svg)](https://nsf.gov/awardsearch/showAward?AWD_ID=1912270)
[![NIH-NIBIB-R01EB029272](https://img.shields.io/badge/NIH_NIBIB-R01EB029272-green.svg)](https://grantome.com/grant/NIH/R01-EB029272-01)
[![NIH-NIBIB-R01EB030896](https://img.shields.io/badge/NIH_NIBIB-R01EB030896-green.svg)](https://grantome.com/grant/NIH/R01-EB030896-01)

## License

Copyright (c) 2026 MEEG Brainlife team. Licensed under AGPL-3.0, see [license.txt](license.txt).
