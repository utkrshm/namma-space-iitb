"""Drive the AR server with a replay walk exactly as the app does, and score the alignment.

  python scripts/arnav_replay_check.py <server url> <scene> <replay dir> <out json> [--every 4]

Sends every ``--every``-th replay frame to POST /localize (multipart, like the app), then for
every frame measures where the server's current floor ← ARCore transform puts the camera,
against the frame's true floor pose (``truth_floor_from_camera``). This is the error with
which route arrows would be drawn. Uses only the HTTP API and the replay folder.
"""

import argparse
import json
import urllib.request
import uuid
from pathlib import Path

import numpy as np


def post_localize(url, meta, jpeg):
    boundary = "----check" + uuid.uuid4().hex
    body = b"".join(
        [
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="meta"\r\n\r\n',
            json.dumps(meta).encode() + b"\r\n",
            f"--{boundary}\r\n".encode(),
            b'Content-Disposition: form-data; name="image"; filename="f.jpg"\r\n',
            b"Content-Type: image/jpeg\r\n\r\n",
            jpeg,
            f"\r\n--{boundary}--\r\n".encode(),
        ]
    )
    request = urllib.request.Request(
        url + "/localize", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"}
    )
    with urllib.request.urlopen(request, timeout=60) as response:
        return json.loads(response.read())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("server")
    parser.add_argument("scene")
    parser.add_argument("replay", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--every", type=int, default=4)
    args = parser.parse_args()

    replay = json.loads((args.replay / "replay.json").read_text())
    session = uuid.uuid4().hex[:8]
    floor_from_arcore, rows = None, []
    for k, frame in enumerate(replay["frames"]):
        sent = None
        if k % args.every == 0:
            meta = {
                "scene": args.scene,
                "session": session,
                "reset": k == 0,
                "rotate_cw": 0,
                "intrinsics": frame["intrinsics"],
                "arcore_from_camera": frame["arcore_from_camera"],
            }
            sent = post_localize(args.server, meta, (args.replay / frame["file"]).read_bytes())
            if sent.get("floor_from_arcore"):
                floor_from_arcore = np.array(sent["floor_from_arcore"])
        row = {"frame": k, "t": frame["t"]}
        if sent is not None:
            row |= {
                "ok": sent["ok"],
                "inliers": sent["inliers"],
                "reason": sent["reason"],
                "accepted": (sent.get("alignment") or {}).get("accepted"),
                "seconds": sent.get("server_seconds"),
            }
        if floor_from_arcore is not None:
            arcore = np.array(frame["arcore_from_camera"]).reshape(4, 4).T
            truth = np.array(frame["truth_floor_from_camera"])
            estimate = floor_from_arcore @ arcore[:, 3]
            row["position_err_m"] = float(np.linalg.norm(estimate[:3] - truth[:3, 3]))
            row["horizontal_err_m"] = float(np.linalg.norm(estimate[:2] - truth[:2, 3]))
        rows.append(row)
        print(row, flush=True)

    errors = np.array([r["horizontal_err_m"] for r in rows if "horizontal_err_m" in r])
    sent = [r for r in rows if "ok" in r]
    first = next((r["frame"] for r in rows if "horizontal_err_m" in r), None)
    summary = {
        "frames": len(rows),
        "sent": len(sent),
        "localised": sum(r["ok"] for r in sent),
        "aligned_from_frame": first,
        "horizontal_err_m_median": float(np.median(errors)) if len(errors) else None,
        "horizontal_err_m_p90": float(np.percentile(errors, 90)) if len(errors) else None,
        "horizontal_err_m_max": float(errors.max()) if len(errors) else None,
        "server_seconds_median": float(np.median([r["seconds"] for r in sent])) if sent else None,
    }
    args.out.write_text(json.dumps({"summary": summary, "rows": rows}, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
