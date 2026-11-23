"""Fresh coffee-room depth evaluation, including real external MVSAnywhere inference."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from paths import require_absent, validate_output

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from mvsa_provenance import digest_source_tree, hub_checkpoint_records, sha256_file

STEREO_COMMIT = "c350b93b25dc84374569298cff05a86c3beda58d"
SPACEGEN_COMMIT = "4dd9053a2514d03a691bdb5af6183053f5ca69f5"
EVALUATION_SOURCES = (
    "evaluate.py",
    "paths.py",
    "pipeline.py",
    "pipeline_full_evaluate.py",
    "pipeline_full_sfm.py",
    "pipeline_mvsa.py",
    "pipeline_partial.py",
    "pipeline_scale.py",
    "pipeline_sfm.py",
    "run_full.py",
    "mvsa_fusion_corrected/corrected_run.py",
    "mvsa_fusion_corrected/score.py",
)


def interpreter_path(path):
    """Keep the executable symlink so Python can find its virtual environment."""
    return Path(os.path.abspath(Path(path).expanduser()))


def evaluation_fingerprint(directory):
    """Hash the explicitly used source files, independently of generated artifacts."""
    files = {}
    for name in sorted(EVALUATION_SOURCES):
        path = directory / name
        if not path.is_file() or path.is_symlink():
            raise ValueError(f"Missing or symlinked evaluation source: {path}")
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    aggregate = hashlib.sha256(json.dumps(files, sort_keys=True).encode()).hexdigest()
    return {"aggregate": aggregate, "files": files}


def runtime_inventory(python):
    output = subprocess.check_output(
        [
            str(python),
            "-c",
            "import sys,importlib.metadata as m,json; print(json.dumps({'python':sys.version,'executable':sys.executable,'prefix':sys.prefix,'base_prefix':sys.base_prefix,'packages':sorted(str(d.metadata['Name'])+'=='+d.version for d in m.distributions())}))",
        ],
        text=True,
    )
    return json.loads(output)


def digest_tree(path):
    """Hash names and bytes, not just timestamps; reject links and missing inputs."""
    path = Path(path)
    if not path.exists() or path.is_symlink():
        raise ValueError(f"Missing or symlinked input: {path}")
    files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
    if not files:
        raise ValueError(f"Empty input: {path}")
    result = hashlib.sha256()
    for file in files:
        if file.is_symlink():
            raise ValueError(f"Symlinked input: {file}")
        result.update((file.name if path.is_file() else file.relative_to(path).as_posix()).encode())
        result.update(b"\0")
        with file.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                result.update(block)
    return result.hexdigest()


def checkout(path, expected):
    def git(*args):
        return subprocess.check_output(["git", "-C", str(path), *args], text=True).strip()

    commit = git("rev-parse", "HEAD")
    if commit != expected or git("status", "--porcelain", "--untracked-files=all"):
        raise ValueError(f"Expected clean checkout {expected}: {path} (HEAD {commit})")
    return commit


def track_steps(track):
    """Order the actual per-track subprocesses; Niantic runs between preparation and publication."""
    if track not in ('supplied', 'exhaustive'):
        raise ValueError(f'Unknown track: {track}')
    return [
        ('pipeline_partial.py', '--track', track),
        ('niantic',),
        ('pipeline_mvsa.py', '--track', track),
        ('mvsa_fusion_corrected/corrected_run.py', track),
        ('pipeline_scale.py', '--track', track),
        ('mvsa_fusion_corrected/score.py', track),
        ('pipeline_full_evaluate.py', track),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in (
        "data",
        "out",
        "stereo-repo",
        "spacegen-repo",
        "mvsa-repo",
        "weights",
        "mvsa-python",
        "metric-model",
        "relative-model",
    ):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--mvsa-commit", required=True, help="Full 40-character MVSAnywhere commit")
    parser.add_argument('--mvsa-dinov2-source-sha256', required=True,
                        help='SHA-256 tree digest of cached local DINOv2 source')
    parser.add_argument("--track", choices=("supplied", "exhaustive", "both"), default="both")
    args = parser.parse_args()
    paths = {
        name: getattr(args, name).expanduser().resolve()
        for name in (
            "data",
            "out",
            "stereo_repo",
            "spacegen_repo",
            "mvsa_repo",
            "weights",
            "metric_model",
            "relative_model",
        )
    }
    paths["mvsa_python"] = interpreter_path(args.mvsa_python)
    if len(args.mvsa_commit) != 40:
        parser.error("--mvsa-commit must be a full commit hash")
    if paths["out"].exists() or Path(args.out).is_symlink():
        parser.error("--out must not exist; runs never reuse or overwrite a baseline")
    for name in ("data", "stereo_repo", "spacegen_repo", "mvsa_repo", "weights",
                 "metric_model", "relative_model", "mvsa_python"):
        try:
            validate_output(paths["out"], paths[name])
        except ValueError as exc:
            parser.error(str(exc))
    try:
        validate_output(paths["out"], HERE.parent)
    except ValueError as exc:
        parser.error(str(exc))
    commits = {
        "stereo": checkout(paths["stereo_repo"], STEREO_COMMIT),
        "spacegen": checkout(paths["spacegen_repo"], SPACEGEN_COMMIT),
        "mvsanywhere": checkout(paths["mvsa_repo"], args.mvsa_commit),
    }
    infer = paths["spacegen_repo"] / "spacegen/scripts/mvsanywhere_infer.py"
    if not infer.is_file() or not paths["mvsa_python"].is_file():
        parser.error("Missing MVSAnywhere inference script or Python interpreter")
    hashes = {
        name: digest_tree(paths[name])
        for name in ("data", "weights", "metric_model", "relative_model")
    }
    hero = paths['weights'] / 'mvsanywhere_hero.ckpt'
    hashes['mvsa_hero_checkpoint_sha256'] = sha256_file(hero)
    hashes["evaluation_scripts"] = evaluation_fingerprint(HERE)
    hashes['mvsa_provenance_script'] = digest_tree(HERE.parent / 'mvsa_provenance.py')
    hashes['mvsa_offline_script'] = digest_tree(HERE.parent / 'mvsa_offline.py')
    stereo_scripts = HERE.parent / "stereo"
    hashes["relocated_stereo_scripts"] = {
        name: digest_tree(stereo_scripts / name)
        for name in ("stereo_first_experiment.py", "stereo_primary_independent.py")
    }
    env = os.environ.copy()
    env.update(
        EVAL_DATA=str(paths["data"]),
        EVAL_OUT=str(paths["out"]),
        EVAL_STEREO_REPO=str(paths["stereo_repo"]),
        EVAL_SPACEGEN_REPO=str(paths["spacegen_repo"]),
        EVAL_MVSA_REPO=str(paths["mvsa_repo"]),
        EVAL_MVSA_WEIGHTS=str(paths["weights"]),
        EVAL_METRIC_MODEL=str(paths["metric_model"]),
        EVAL_RELATIVE_MODEL=str(paths["relative_model"]),
    )
    env["PYTHONPATH"] = os.pathsep.join(
        (str(paths["spacegen_repo"] / "spacegen/src"), env.get("PYTHONPATH", ""))
    )
    hub_inputs = hub_checkpoint_records(paths['mvsa_python'], env)
    validate_output(paths['out'], Path(hub_inputs['hub_dir']))
    dinov2 = Path(hub_inputs['hub_dir']) / 'facebookresearch_dinov2_main'
    dinov2_hash = digest_source_tree(dinov2)
    if dinov2_hash != args.mvsa_dinov2_source_sha256:
        parser.error('DINOv2 Torch Hub source tree SHA-256 mismatch')
    hashes['mvsa_torch_hub'] = hub_inputs
    hashes['mvsa_dinov2_source_tree'] = {'path': str(dinov2), 'sha256': dinov2_hash}
    module_path = subprocess.check_output(
        [sys.executable, "-c", "import spacegen; print(spacegen.__file__)"], env=env, text=True
    ).strip()
    if not Path(module_path).resolve().is_relative_to(paths["spacegen_repo"] / "spacegen/src"):
        raise ValueError(f"Wrong spacegen import: {module_path}")
    runtime = {}
    for name, python in (("pipeline", sys.executable), ("mvsanywhere", str(paths["mvsa_python"]))):
        runtime[name] = runtime_inventory(python)
    paths["out"].mkdir(parents=True, exist_ok=False)
    record = {
        "paths": {k: str(v) for k, v in paths.items()},
        "mvsa_python_resolved_target": str(paths["mvsa_python"].resolve()),
        "commits": commits,
        "sha256": hashes,
        "track": args.track,
        "mvsa_long_side": 640,
        "spacegen_import": module_path,
        "runtime": runtime,
    }
    (paths["out"] / "run_provenance.json").write_text(json.dumps(record, indent=2) + "\n")

    def run(script, *arguments):
        subprocess.run([sys.executable, str(HERE / script), *arguments], env=env, check=True)

    run("pipeline.py")
    run("pipeline_sfm.py")
    run("pipeline_full_sfm.py")
    tracks = ("supplied", "exhaustive") if args.track == "both" else (args.track,)
    for track in tracks:
        track_out = paths["out"] / "full_runs" / track
        for step in track_steps(track):
            if step[0] != 'niantic':
                run(*step)
                continue
            if hub_checkpoint_records(paths['mvsa_python'], env) != hub_inputs:
                raise RuntimeError('MVSAnywhere Torch Hub checkpoints changed since preflight')
            job = track_out / "depth/mvsa_job.npz"
            require_absent(track_out / 'mvsa_fingerprint.json')
            # The external script resumes by filename; a new directory is mandatory.
            require_absent(track_out / 'depth/mvsa')
            fingerprint = {"job": digest_tree(job), "inputs": hashes, "commits": commits, "long_side": 640}
            (track_out / "mvsa_fingerprint.json").write_text(json.dumps(fingerprint, indent=2) + "\n")
            subprocess.run([str(paths["mvsa_python"]), str(HERE.parent / 'mvsa_offline.py'),
                            '--dinov2-source-sha256', dinov2_hash,
                            '--dinov2-sha256', hub_inputs['checkpoints']['dinov2_vitb14_pretrain.pth']['sha256'],
                            '--resnet-sha256', hub_inputs['checkpoints']['resnet18_lpf4_finetune-8cc58f59.pth']['sha256'],
                            '--hero-checkpoint', str(hero), '--hero-sha256', hashes['mvsa_hero_checkpoint_sha256'],
                            str(infer), str(track_out),
                            "--repo", str(paths["mvsa_repo"]), "--weights", str(paths["weights"]),
                            "--long-side", "640"], env=env, check=True)


if __name__ == "__main__":
    main()
