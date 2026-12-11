"""Run COLMAP's mapper in another Python environment (the GPU build of pycolmap).

  <colmap python> -I colmap_subprocess.py <database> <images> <sparse dir> <global|incremental>

Standalone on purpose: it imports only pycolmap, so it runs in an environment that has a
CUDA-enabled pycolmap (Ceres with cuDSS) but none of spacegen's dependencies. Options are the
same as ``mapping.run_mapper`` in-process, with GPU solvers requested. Writes each model to
``<sparse dir>/<k>/`` (unsorted) and prints one JSON line with their registered-image counts.
"""

import json
import sys
from pathlib import Path

import pycolmap


def main() -> None:
    database, images, sparse, mapper = sys.argv[1], sys.argv[2], Path(sys.argv[3]), sys.argv[4]
    if not pycolmap.has_cuda:
        raise SystemExit(f"pycolmap at {pycolmap.__file__} has no CUDA")

    if mapper == "global":
        options = pycolmap.GlobalPipelineOptions()
        options.mapper.bundle_adjustment.ceres.use_gpu = True
        options.mapper.global_positioning.use_gpu = True
        models = pycolmap.global_mapping(database, images, sparse, options)
    elif mapper == "incremental":
        options = pycolmap.IncrementalPipelineOptions()
        options.ba_global_function_tolerance = 1e-6
        options.ba_use_gpu = True
        models = pycolmap.incremental_mapping(database, images, sparse, options)
    else:
        raise SystemExit(f"Unknown mapper {mapper}")

    print(
        json.dumps(
            {
                "models": [model.num_reg_images() for model in models.values()],
                "pycolmap": pycolmap.__version__,
            }
        )
    )


if __name__ == "__main__":
    main()
