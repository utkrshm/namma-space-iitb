"""Run an external Niantic script with verified local Torch Hub source and weights."""
import argparse
import runpy
import sys
from pathlib import Path

import torch
from mvsa_provenance import digest_source_tree, install_offline_torch_hub, verify_hash


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dinov2-source-sha256', required=True)
    parser.add_argument('--dinov2-sha256', required=True)
    parser.add_argument('--resnet-sha256', required=True)
    parser.add_argument('--hero-checkpoint', required=True, type=Path)
    parser.add_argument('--hero-sha256', required=True)
    parser.add_argument('script', type=Path)
    parser.add_argument('script_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()

    dinov2 = Path(torch.hub.get_dir()) / 'facebookresearch_dinov2_main'
    if digest_source_tree(dinov2) != args.dinov2_source_sha256:
        raise ValueError('DINOv2 Torch Hub source tree SHA-256 mismatch')
    checkpoints = Path(torch.hub.get_dir()) / 'checkpoints'
    verify_hash(checkpoints / 'dinov2_vitb14_pretrain.pth', args.dinov2_sha256)
    verify_hash(checkpoints / 'resnet18_lpf4_finetune-8cc58f59.pth', args.resnet_sha256)
    verify_hash(args.hero_checkpoint, args.hero_sha256)
    if args.script_args.count('--weights') != 1:
        raise ValueError('External Niantic script requires exactly one --weights directory')
    index = args.script_args.index('--weights')
    if index + 1 >= len(args.script_args) or (Path(args.script_args[index + 1]) / 'mvsanywhere_hero.ckpt').resolve() != args.hero_checkpoint.resolve():
        raise ValueError('Verified hero checkpoint does not match external --weights directory')
    sys.dont_write_bytecode = True
    install_offline_torch_hub(dinov2)
    sys.argv = [str(args.script), *args.script_args]
    runpy.run_path(str(args.script), run_name='__main__')


if __name__ == '__main__':
    main()
