"""Validate local MVSAnywhere source and Torch Hub inputs without loading a model."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

HUB_CHECKPOINTS = ('dinov2_vitb14_pretrain.pth', 'resnet18_lpf4_finetune-8cc58f59.pth')


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def digest_source_tree(root):
    """Hash all relative file names and contents, including executable bytecode."""
    root = Path(root)
    if not root.is_dir() or root.is_symlink():
        raise ValueError(f'Missing or symlinked source tree: {root}')
    digest = hashlib.sha256()
    entries = sorted(root.rglob('*'))
    if any(p.is_symlink() for p in entries):
        raise ValueError(f'Symlink in source tree: {root}')
    files = [p for p in entries if p.is_file()]
    if not files or not (root / 'hubconf.py').is_file():
        raise ValueError(f'Incomplete Torch Hub source tree: {root}')
    for path in files:
        digest.update(path.relative_to(root).as_posix().encode())
        digest.update(b'\0')
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def verify_hash(path, expected):
    if len(expected) != 64 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Expected a full lowercase SHA-256')
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f'SHA-256 mismatch: {path}')
    return actual


def verify_checkout(repo, expected):
    if len(expected) != 40 or any(c not in '0123456789abcdef' for c in expected):
        raise ValueError('Expected a full lowercase MVSAnywhere commit')
    repo = Path(repo).resolve()
    commit = subprocess.check_output(['git', '-C', str(repo), 'rev-parse', 'HEAD'], text=True).strip()
    dirty = subprocess.check_output(['git', '-C', str(repo), 'status', '--porcelain', '--untracked-files=all'], text=True)
    if commit != expected or dirty:
        raise ValueError(f'MVSAnywhere checkout is dirty or differs from {expected}')
    if not (repo / 'hubconf.py').is_file():
        raise ValueError('MVSAnywhere hubconf.py missing')
    return commit


def hub_checkpoint_records(python, env=None):
    """Resolve Torch Hub with the same interpreter and environment as inference."""
    env = os.environ.copy() if env is None else env
    value = subprocess.check_output([str(python), '-c',
        'import json,torch; print(json.dumps(torch.hub.get_dir()))'], env=env, text=True)
    hub = Path(json.loads(value)).expanduser().resolve()
    records = {}
    for name in HUB_CHECKPOINTS:
        path = hub / 'checkpoints' / name
        if not path.is_file():
            raise FileNotFoundError(f'Missing required Torch Hub checkpoint: {path}')
        records[name] = {'path': str(path.resolve()), 'sha256': sha256_file(path)}
    return {'hub_dir': str(hub), 'checkpoints': records}


def install_offline_torch_hub(dinov2):
    """Use the verified local DINOv2 tree and reject Torch Hub downloads."""
    import torch

    original_load = torch.hub.load

    def local_hub_load(repo_or_dir, model, *positional, **kwargs):
        if repo_or_dir not in ('facebookresearch/dinov2', 'facebookresearch/dinov2:main'):
            raise RuntimeError(f'Unapproved Torch Hub repository: {repo_or_dir}')
        if kwargs.pop('source', 'github') != 'github':
            raise RuntimeError('Unexpected Torch Hub source')
        return original_load(str(dinov2), model, *positional, source='local', **kwargs)

    def no_download(url, dst, *positional, **kwargs):
        if (url == 'https://storage.googleapis.com/niantic-lon-static/research/mvsanywhere/mvsanywhere_hero.ckpt'
                and str(dst) == 'mvsanywhere_hero.ckpt'):
            return
        raise RuntimeError(f'Torch Hub download refused: {url}')

    torch.hub.load = local_hub_load
    torch.hub.download_url_to_file = no_download
