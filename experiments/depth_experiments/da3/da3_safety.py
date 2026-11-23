"""Protect WP2_ROOT stage outputs from inputs and previously produced results."""
import os
from pathlib import Path

SCENES = ('vyas_room_r2', 'room_m_block_v4', 'new_home_r2')


def protect(output, root):
    output = Path(output)
    if output.is_symlink():
        raise ValueError(f'Refusing symlink output: {output}')
    destination = output.resolve()
    inputs = [Path(root) / scene for scene in SCENES]
    inputs += [output.parent / 'da3_benchmark', Path(__file__).resolve().parents[1]]
    for name in ('MVSANYWHERE_REPO', 'MVSANYWHERE_WEIGHTS', 'DA3_SOURCE', 'DA3_SNAPSHOT', 'DA3_CHECKPOINT'):
        if os.environ.get(name):
            inputs.append(Path(os.environ[name]))
    for source in inputs:
        source = source.resolve()
        if destination.is_relative_to(source) or source.is_relative_to(destination):
            raise ValueError(f'Output and input/source must be separate: {destination}, {source}')


def require_absent(path):
    if path.exists() or path.is_symlink():
        raise FileExistsError(f'Refusing existing stage output: {path}')
