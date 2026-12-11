"""Fresh CPU-only COLMAP SIFT reconstruction compatible with pycolmap 4.2."""

from __future__ import annotations

import os
from pathlib import Path

import pycolmap


def configured_path(name):
    value = os.environ.get(name)
    if not value:
        raise RuntimeError(f"Set {name} to a capture or output directory")
    return Path(value).expanduser().resolve()


def main():
    capture = configured_path("EVAL_DATA")
    output_root = configured_path("EVAL_OUT")
    output = output_root / "sfm"
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Refusing existing SfM output: {output}")

    images = capture / "images"
    names = sorted(path.name for path in images.glob("frame_*.jpg"))
    if len(names) < 3:
        raise FileNotFoundError(f"Need at least three frame_*.jpg images in {images}")
    output.mkdir(parents=True)
    sparse = output / "sparse"
    sparse.mkdir()
    database = output / "database.db"

    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = "808.3267179924594,806.7632636144037,369.2493327511935,504.2194704960317"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 6
    extraction.max_image_size = 994
    extraction.sift.max_num_features = 4096
    extraction.sift.first_octave = 0

    # pycolmap 4.2 takes the camera model from reader_options. Its
    # extract_features() API has no camera_model keyword argument.
    pycolmap.extract_features(
        str(database), str(images), image_names=names,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=extraction,
        device=pycolmap.Device.cpu,
    )

    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = min(10, len(names) - 1)
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 6
    pycolmap.match_sequential(
        str(database), matching_options=matching,
        pairing_options=pairing, device=pycolmap.Device.cpu,
    )

    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = 6
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    options.max_num_models = 5
    options.max_runtime_seconds = 1800
    models = pycolmap.incremental_mapping(
        str(database), str(images), str(sparse), options,
    )
    if not models:
        raise RuntimeError("Fresh image-only SfM registered no cameras")
    for model_id, model in models.items():
        print(f"model {model_id}: {model.summary()}", flush=True)


if __name__ == "__main__":
    main()
