#!/usr/bin/env python3
"""Text-prompt detection: photos + prompts -> detections JSON for splat_mask_voting.py.
No API key and no training: YOLOE (open vocabulary, MobileCLIP text encoder) turns each prompt into a detector.
Output format matches the Roboflow cache: {"images/f_001.jpg": [{"class","conf","box":[x0,y0,x1,y1]}]}"""
import argparse, json, os, time
from ultralytics import YOLOE

ap = argparse.ArgumentParser()
ap.add_argument("--root", required=True)
ap.add_argument("--prompts", required=True, help='JSON {"class_name": "text prompt", ...}')
ap.add_argument("--weights", default="yoloe-11s-seg.pt")
ap.add_argument("--conf", type=float, default=0.15)
ap.add_argument("--out", default="detections_cache.json")
ap.add_argument("--imgsz", type=int, default=960)
a = ap.parse_args()

prompts = json.loads(a.prompts)
# a prompt may list several phrasings, "toy robot|ball robot|BB-8": each becomes a detector class, all count for the object
texts, names = [], []
for n, p in prompts.items():
    for t in p.split("|"):
        texts.append(t.strip()); names.append(n)
model = YOLOE(a.weights)
model.set_classes(texts, model.get_text_pe(texts))
T = json.load(open(os.path.join(a.root, "transforms.json")))
dets, t0 = {}, time.time()
for fr in T["frames"]:
    r = model.predict(os.path.join(a.root, fr["file_path"]), conf=a.conf, imgsz=a.imgsz, verbose=False)[0]
    best = {}
    for b, c, k in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
        n = names[int(k)]
        if n not in best or c > best[n]["conf"]:          # one instance per class per view
            best[n] = {"class": n, "conf": round(c, 3), "box": [round(x, 1) for x in b]}
    dets[fr["file_path"]] = list(best.values())
dt = time.time() - t0
json.dump(dets, open(a.out, "w"), indent=1)
hit = {n: sum(any(d["class"] == n for d in v) for v in dets.values()) for n in prompts}
print(f"[detect] {len(dets)} photos in {dt:.1f}s ({dt/len(dets):.2f}s/photo); views with each object: {hit}")