"""Independent COLMAP SIFT reconstruction, using input images and known intrinsics.

CPU-only pycolmap fallback, not the R2 ALIKED/LightGlue pipeline. It does not use
dataset poses, depth, or reference geometry. Outputs and logs belong to OUT/sfm.
"""

import pycolmap
from paths import configured, require_absent

DATA = configured("EVAL_DATA")
OUT = configured("EVAL_OUT") / "sfm"


def main():
    require_absent(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    sparse = OUT / "sparse"
    sparse.mkdir(exist_ok=True)
    db = OUT / "database.db"
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "PINHOLE"
    reader.camera_params = "808.3267179924594,806.7632636144037,369.2493327511935,504.2194704960317"
    extraction = pycolmap.FeatureExtractionOptions()
    extraction.num_threads = 6
    extraction.max_image_size = 994
    extraction.sift.max_num_features = 4096
    extraction.sift.first_octave = 0
    pycolmap.extract_features(
        str(db),
        str(DATA / "images"),
        camera_mode=pycolmap.CameraMode.SINGLE,
        camera_model="PINHOLE",
        reader_options=reader,
        extraction_options=extraction,
        device=pycolmap.Device.cpu,
    )

    pairing = pycolmap.SequentialPairingOptions()
    pairing.overlap = 10
    matching = pycolmap.FeatureMatchingOptions()
    matching.num_threads = 6
    pycolmap.match_sequential(
        str(db), matching_options=matching, pairing_options=pairing, device=pycolmap.Device.cpu
    )
    options = pycolmap.IncrementalPipelineOptions()
    options.num_threads = 6
    options.ba_refine_focal_length = False
    options.ba_refine_extra_params = False
    options.max_num_models = 5
    options.max_runtime_seconds = 1800
    models = pycolmap.incremental_mapping(str(db), str(DATA / "images"), str(sparse), options)
    for key, model in models.items():
        print("model", key, model.summary(), flush=True)


if __name__ == "__main__":
    main()
