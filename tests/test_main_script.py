"""Tests for the `main` shell script (license handling), with a fake singularity."""

import json
import os
import shutil
import stat
import subprocess

import pytest

APP_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
CANARY = 'canary-license-text-4242'


@pytest.fixture
def workdir(tmp_path):
    """A working directory holding a copy of `main` and a fake singularity on PATH."""
    shutil.copy(os.path.join(APP_DIR, 'main'), tmp_path / 'main')
    (tmp_path / 'license.txt').write_text('repo license, must survive\n')
    bindir = tmp_path / 'bin'
    bindir.mkdir()
    fake = bindir / 'singularity'
    fake.write_text('#!/bin/bash\n'
                    'printf "%s\\n" "$@" > fake_singularity_args.txt\n'
                    'src=${4%%:*}; cp "$src" bound_license_copy.txt\n')
    fake.chmod(fake.stat().st_mode | stat.S_IXUSR)
    return tmp_path


def run_main(workdir, **extra_env):
    env = {k: v for k, v in os.environ.items() if k not in ('FS_LICENSE', 'FREESURFER_LICENSE')}
    env['PATH'] = f"{workdir / 'bin'}{os.pathsep}{env['PATH']}"
    env.update(extra_env)
    return subprocess.run(['bash', 'main'], cwd=workdir, capture_output=True, text=True, env=env)


def test_license_file_is_bound_and_kept_out_of_the_log(workdir):
    license_file = workdir / 'resource_license.txt'
    license_file.write_text(f'someone@example.org\n{CANARY}\n')
    proc = run_main(workdir, FS_LICENSE=str(license_file))
    assert proc.returncode == 0, proc.stderr
    assert CANARY not in proc.stdout + proc.stderr           # `set -x` must not echo the license
    assert CANARY in (workdir / 'bound_license_copy.txt').read_text()
    args = (workdir / 'fake_singularity_args.txt').read_text().splitlines()
    assert args[:3] == ['--silent', 'exec', '-B']
    assert args[3].endswith('freesurfer_license.txt:/opt/freesurfer/license.txt')
    assert '--env' in args and 'FS_LICENSE=/opt/freesurfer/license.txt' in args
    assert 'docker://brainlifemeeg/mne-freesurfer:1.12.1-7.4.1-r1' in args
    assert args[-3:] == ['python3', '-u', 'main.py']
    assert not (workdir / 'freesurfer_license.txt').exists()  # removed at exit
    assert (workdir / 'license.txt').read_text() == 'repo license, must survive\n'


def test_license_text_variable_is_supported(workdir):
    proc = run_main(workdir, FREESURFER_LICENSE=f'someone@example.org\n{CANARY}')
    assert proc.returncode == 0, proc.stderr
    assert CANARY not in proc.stdout + proc.stderr
    assert CANARY in (workdir / 'bound_license_copy.txt').read_text()


def test_missing_license_writes_a_clean_error(workdir):
    proc = run_main(workdir)
    assert proc.returncode == 1
    assert not (workdir / 'fake_singularity_args.txt').exists()
    product = json.loads((workdir / 'product.json').read_text())['brainlife']
    assert product[0]['type'] == 'error' and 'FreeSurfer license not found' in product[0]['msg']
    assert (workdir / 'license.txt').read_text() == 'repo license, must survive\n'
