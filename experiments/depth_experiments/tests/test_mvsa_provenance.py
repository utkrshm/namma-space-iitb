import hashlib
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('mvsa_provenance_test', ROOT / 'mvsa_provenance.py')
mvsa = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mvsa)


def test_interpreter_cache_resolution_hashes_and_missing(tmp_path):
    torch_home = tmp_path / 'chosen-torch-home'
    checkpoints = torch_home / 'hub/checkpoints'
    checkpoints.mkdir(parents=True)
    env = os.environ | {'TORCH_HOME': str(torch_home), 'XDG_CACHE_HOME': str(tmp_path / 'other')}
    with pytest.raises(FileNotFoundError, match='dinov2'):
        mvsa.hub_checkpoint_records(sys.executable, env)
    for name in mvsa.HUB_CHECKPOINTS:
        (checkpoints / name).write_bytes(name.encode())
    record = mvsa.hub_checkpoint_records(sys.executable, env)
    assert record['hub_dir'] == str(torch_home / 'hub')
    for name in mvsa.HUB_CHECKPOINTS:
        assert record['checkpoints'][name]['path'] == str(checkpoints / name)
        assert record['checkpoints'][name]['sha256'] == hashlib.sha256(name.encode()).hexdigest()
    original = record['checkpoints'][mvsa.HUB_CHECKPOINTS[0]]['sha256']
    (checkpoints / mvsa.HUB_CHECKPOINTS[0]).write_bytes(b'changed')
    assert mvsa.hub_checkpoint_records(sys.executable, env)['checkpoints'][mvsa.HUB_CHECKPOINTS[0]]['sha256'] != original


def test_hash_checks_and_cached_source_tree(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    hubconf = source / 'hubconf.py'
    hubconf.write_text('x = 1\n')
    digest = mvsa.digest_source_tree(source)
    assert mvsa.verify_hash(hubconf, hashlib.sha256(hubconf.read_bytes()).hexdigest())
    with pytest.raises(ValueError, match='mismatch'):
        mvsa.verify_hash(hubconf, '0' * 64)
    with pytest.raises(ValueError, match='full lowercase'):
        mvsa.verify_hash(hubconf, 'not-a-hash')
    hubconf.write_text('x = 2\n')
    assert mvsa.digest_source_tree(source) != digest
    cache = source / '__pycache__'
    cache.mkdir()
    digest = mvsa.digest_source_tree(source)
    (cache / 'hubconf.cpython-311.pyc').write_bytes(b'bytecode')
    assert mvsa.digest_source_tree(source) != digest
    (source / 'link').symlink_to(hubconf)
    with pytest.raises(ValueError, match='Symlink'):
        mvsa.digest_source_tree(source)


def test_niantic_entrypoint_requires_explicit_provenance():
    script = ROOT / 'da3/infer_mvsa.py'
    result = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    assert result.returncode != 0
    assert '--mvsa-revision' in result.stderr and '--weights-sha256' in result.stderr
    assert '--dinov2-source-sha256' in result.stderr


def test_offline_hub_rejects_unapproved_downloads(tmp_path):
    directory = ROOT / 'da3'
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location('local_mvsa_runner', directory / 'infer_mvsa.py')
    runner = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(runner)
    old_load, old_download = torch.hub.load, torch.hub.download_url_to_file
    try:
        runner.install_offline_torch_hub(tmp_path)
        with pytest.raises(RuntimeError, match='Unapproved'):
            torch.hub.load('someone/untrusted', 'anything')
        with pytest.raises(RuntimeError, match='download refused'):
            torch.hub.download_url_to_file('https://example.com/model.pth', str(tmp_path / 'weights'))
        with pytest.raises(RuntimeError, match='download refused'):
            torch.hub.download_url_to_file(
                'https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt',
                str(tmp_path / 'unexpected'),
            )
    finally:
        torch.hub.load, torch.hub.download_url_to_file = old_load, old_download
        sys.path.remove(str(directory))


def test_offline_launcher_checks_files_before_real_entrypoint(tmp_path):
    home = tmp_path / 'torch'
    hub = home / 'hub'
    source = hub / 'facebookresearch_dinov2_main'
    source.mkdir(parents=True)
    (source / 'hubconf.py').write_text('x = 1\n')
    checkpoints = hub / 'checkpoints'
    checkpoints.mkdir()
    for name in mvsa.HUB_CHECKPOINTS:
        (checkpoints / name).write_bytes(name.encode())
    hero = tmp_path / 'mvsanywhere_hero.ckpt'
    hero.write_bytes(b'checkpoint')
    real_script = ROOT.parents[1] / 'spacegen/scripts/mvsanywhere_infer.py'
    command = [sys.executable, str(ROOT / 'mvsa_offline.py'),
               '--dinov2-source-sha256', mvsa.digest_source_tree(source),
               '--dinov2-sha256', mvsa.sha256_file(checkpoints / mvsa.HUB_CHECKPOINTS[0]),
               '--resnet-sha256', mvsa.sha256_file(checkpoints / mvsa.HUB_CHECKPOINTS[1]),
               '--hero-checkpoint', str(hero), '--hero-sha256', mvsa.sha256_file(hero),
               str(real_script), '--help', '--weights', str(tmp_path)]
    env = os.environ | {'TORCH_HOME': str(home), 'PYTHONDONTWRITEBYTECODE': '1'}
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert result.returncode == 0 and '--long-side' in result.stdout
    hero.write_bytes(b'changed')
    result = subprocess.run(command, env=env, capture_output=True, text=True, check=False)
    assert result.returncode != 0 and 'SHA-256 mismatch' in result.stderr


def test_real_checkout_revision_when_available():
    repo = os.environ.get('MVSA_SOURCE_FOR_TEST')
    if not repo:
        pytest.skip('Set MVSA_SOURCE_FOR_TEST to a clean real MVSAnywhere checkout')
    commit = subprocess.check_output(['git', '-C', repo, 'rev-parse', 'HEAD'], text=True).strip()
    assert mvsa.verify_checkout(repo, commit) == commit
    with pytest.raises(ValueError, match='dirty or differs'):
        mvsa.verify_checkout(repo, '0' * 40)
