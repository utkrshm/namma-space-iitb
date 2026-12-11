"""Validate and safely orchestrate commands for a fresh-SfM 3DGS run."""

import argparse
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REQUIRED_STAGES = ("mvsa", "silica", "align", "floor", "prepare", "train")


def load_manifest(path):
    manifest_path = path.resolve()
    data = json.loads(manifest_path.read_text())
    for field in ("scene_id", "sfm_dir", "images_dir", "intrinsics", "poses", "scene_scale", "commands"):
        if field not in data:
            raise ValueError(f"manifest missing required field: {field}")
    for field in ("sfm_dir", "images_dir", "intrinsics", "poses"):
        if not Path(data[field]).exists():
            raise ValueError(f"manifest {field} path does not exist: {data[field]}")
    scale = data["scene_scale"]
    if not isinstance(scale, dict) or not scale.get("units") or not scale.get("provenance"):
        raise ValueError("scene_scale requires units and provenance")
    commands = data["commands"]
    if not isinstance(commands, dict) or any(stage not in commands for stage in REQUIRED_STAGES):
        raise ValueError(f"commands must define stages: {', '.join(REQUIRED_STAGES)}")
    for stage, command in commands.items():
        if not isinstance(command, list) or not command or not all(isinstance(arg, str) for arg in command):
            raise ValueError(f"command for {stage} must be a nonempty argument array")
    return manifest_path, data


def pid_is_running(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true")
    parser.add_argument("--wait-pid", type=int, default=1542308)
    parser.add_argument("--poll-seconds", type=float, default=10)
    parser.add_argument("--logs", type=Path, help="log directory; defaults beside manifest")
    args = parser.parse_args()
    manifest_path, manifest = load_manifest(args.manifest)
    print(f"Manifest valid: {manifest_path}; scene={manifest['scene_id']}")
    if args.validate_only:
        return 0
    if args.wait_pid <= 0 or args.poll_seconds <= 0:
        parser.error("wait PID and poll interval must be positive")

    log_dir = (args.logs or manifest_path.parent / "logs").resolve()
    log_dir.mkdir(parents=True, exist_ok=True)
    while pid_is_running(args.wait_pid):
        print(f"GPU owner PID {args.wait_pid} is active; waiting without signaling it", flush=True)
        time.sleep(args.poll_seconds)

    for stage in REQUIRED_STAGES:
        command = manifest["commands"][stage] + ["--manifest", str(manifest_path)]
        log_path = log_dir / f"{stage}.log"
        with log_path.open("w") as log:
            log.write(f"started_utc={datetime.now(timezone.utc).isoformat()}\ncommand={json.dumps(command)}\n")
            log.flush()
            result = subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False)
        print(f"{stage}: exit={result.returncode} log={log_path}")
        if result.returncode:
            print(f"Pipeline stopped at failed stage {stage}", file=sys.stderr)
            return result.returncode
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
