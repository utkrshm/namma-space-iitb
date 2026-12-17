"""Second look at each cleaned landmark: two clear crops (box drawn) and a yes/no question to the same VLM.
Writes labeling/verify/requests.jsonl for worker.py; clean_pois.py drops landmarks the model rejects."""
import json, sys
from pathlib import Path
import cv2, numpy as np
scene = Path(sys.argv[1]); out = Path("/home/utkarsh/final_capture/labeling/verify")
frames = Path("/home/utkarsh/namma-space-iitb-vyas/outputs/spacegen/final_capture/frames/images")
DEF = {"door": "a door or doorway (closed, open or glass)", "fire extinguisher": "a fire extinguisher cylinder or its wall cabinet",
       "fire exit": "an emergency/fire exit sign, or the exit door it marks", "podium": "a lectern or podium (a stand a speaker talks from)",
       "stage": "a raised stage or platform for speakers/performers", "stairs": "a staircase", "lift": "an elevator door or lift lobby",
       "restroom": "a toilet/washroom door or its sign", "reception": "a reception or help desk", "projector screen": "a projector screen or large presentation display",
       "fire alarm / hose reel": "a fire alarm panel, manual call point or fire hose reel", "first aid": "a first-aid box or sign",
       "evacuation plan": "an emergency evacuation plan (a floor map on the wall)"}
def clarity(e):
    x1, y1, x2, y2 = e["bbox_0_1000"]; d = e.get("depth_median", 9); area = (x2 - x1) * (y2 - y1) / 1e6
    return (x1 > 15 and y1 > 15 and x2 < 985 and y2 < 985, 0.01 <= area <= 0.35, 1.0 <= d <= 4.0, -abs(d - 2.0))
with open(out / "requests.jsonl", "w") as w:
    for k, p in enumerate(json.loads((scene / "pois.raw.json").read_text())["pois"]):
        ev = sorted(p["evidence"], key=clarity, reverse=True)
        picks = [ev[0]] + [e for e in ev[1:] if e["frame"] != ev[0]["frame"]][:1]
        paths = []
        for n, e in enumerate(picks):
            img = cv2.imread(str(frames / e["frame"])); h, wd = img.shape[:2]
            x1, y1, x2, y2 = (np.array(e["bbox_0_1000"]) / 1000 * [wd, h, wd, h]).astype(int)
            pad = int(0.6 * max(x2 - x1, y2 - y1)) + 60
            cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 255), 4)
            crop = img[max(0, y1 - pad):min(h, y2 + pad), max(0, x1 - pad):min(wd, x2 + pad)]
            path = out / f"{k:04d}_{n}.jpg"; cv2.imwrite(str(path), crop); paths.append(str(path))
        cat = p["category"]
        prompt = (f"These are views from a walkthrough video of an indoor building. The object inside the yellow box was labelled "
                  f"'{cat}', meaning {DEF.get(cat, cat)}. Look only at the object in the yellow box. Is it really {DEF.get(cat, cat)}? "
                  'Answer with one line of minified JSON only: {"verdict":"yes" or "no","what":"what the boxed object actually is, 1-4 words"}')
        w.write(json.dumps({"key": k, "images": paths, "prompt": prompt, "retry_prompt": prompt}) + "\n")
print("requests", k + 1)
