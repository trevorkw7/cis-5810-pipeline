#!/usr/bin/env python3
# notebooks/splat_to_train_midterm_report_demo.ipynb, cell "%%writefile /content/splat_mask_voting.py"; notebooks/noise_reduce__splat_mask_voting.ipynb, cell "%%writefile splat_mask_voting.py"
"""
splat_mask_voting.py  --  label the Gaussians of a splat by voting with 2D masks.

Pipeline
  1. Get 2D detections for every photo (Roboflow API, cached to JSON, or your own JSON).
  2. Turn each detection into a mask (SAM from the box, a Roboflow polygon, or the box itself).
  3. Project every Gaussian centre into every photo (with a z-buffer so hidden
     Gaussians don't vote), and count how often it lands inside a mask of each class.
  4. Gaussians that are inside a class's masks in >= --thresh of the views that see them get
     that class. DBSCAN then splits each class into separate object instances.
  5. Write one .ply per object + the background + a colour-coded debug .ply.

Inputs
  --root    folder containing transforms.json (Nerfstudio format) and the images it points to
  --splat   Gaussian splat .ply exported by `ns-export gaussian-splat`
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np
from PIL import Image
from plyfile import PlyData, PlyElement
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors

SH_C0 = 0.28209479177387814


# ----------------------------------------------------------------------------- loading
def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def load_splat(path):
    ply = PlyData.read(path)
    verts = np.array(ply["vertex"].data)  # writable copy
    names = verts.dtype.names
    xyz = np.stack([verts["x"], verts["y"], verts["z"]], 1).astype(np.float64)
    opacity = (sigmoid(verts["opacity"].astype(np.float32))
               if "opacity" in names else np.ones(len(verts), np.float32))
    rgb = None
    if "f_dc_0" in names:
        dc = np.stack([verts["f_dc_0"], verts["f_dc_1"], verts["f_dc_2"]], 1)
        rgb = np.clip(0.5 + SH_C0 * dc, 0, 1).astype(np.float32)
    return verts, xyz, opacity, rgb


def find_dataparser(explicit):
    if explicit:
        return explicit
    cands = (glob.glob("/content/outputs/**/dataparser_transforms.json", recursive=True)
             + glob.glob("outputs/**/dataparser_transforms.json", recursive=True))
    return max(cands, key=os.path.getmtime) if cands else None


def to_colmap_frame(xyz_ns, dp_path):
    """Undo Nerfstudio's training-time normalisation: p_ns = scale * (R p + t)."""
    d = json.load(open(dp_path))
    M = np.array(d["transform"], dtype=np.float64)
    s = float(d["scale"])
    return (xyz_ns / s - M[:, 3]) @ M[:, :3]


class Cam:
    def __init__(self, fr, T):
        g = lambda k: fr.get(k, T.get(k))
        self.w, self.h = int(g("w")), int(g("h"))
        if g("fl_x") is not None:
            self.fx, self.fy = float(g("fl_x")), float(g("fl_y"))
            self.cx, self.cy = float(g("cx")), float(g("cy"))
        else:  # instant-ngp style
            self.fx = self.fy = 0.5 * self.w / np.tan(0.5 * float(g("camera_angle_x")))
            self.cx, self.cy = self.w / 2, self.h / 2
        c2w = np.array(fr["transform_matrix"], dtype=np.float64)
        self.w2c = np.linalg.inv(c2w)
        self.path = fr["file_path"]


# ----------------------------------------------------------------------------- geometry
def project(xyz, cam, near=1e-3):
    """Nerfstudio/OpenGL camera: looks down -z, y up. Returns pixel coords (in cam.w x cam.h)."""
    R, t = cam.w2c[:3, :3], cam.w2c[:3, 3]
    pc = xyz @ R.T + t
    x, y, z = pc[:, 0], -pc[:, 1], -pc[:, 2]
    ok = z > near
    zs = np.where(ok, z, 1.0)
    u = cam.fx * x / zs + cam.cx
    v = cam.fy * y / zs + cam.cy
    ok &= (u >= 0) & (u < cam.w) & (v >= 0) & (v < cam.h)
    return u, v, z, ok


def visible_points(u, v, z, ok, opaque, cam, cell, ztol):
    """Indices of Gaussians that are in view and not hidden behind a nearer opaque Gaussian."""
    idx = np.nonzero(ok)[0]
    if len(idx) == 0:
        return idx
    gw = int(np.ceil(cam.w / cell))
    gh = int(np.ceil(cam.h / cell))
    cid = (v[idx] // cell).astype(np.int64) * gw + (u[idx] // cell).astype(np.int64)
    zz = z[idx]
    op = opaque[idx]
    zb = np.full(gw * gh, np.inf)
    if op.any():
        c_op, z_op = cid[op], zz[op]
        order = np.lexsort((z_op, c_op))
        cs, zs = c_op[order], z_op[order]
        first = np.ones(len(cs), bool)
        first[1:] = cs[1:] != cs[:-1]
        zb[cs[first]] = zs[first]
    return idx[zz <= zb[cid] * (1.0 + ztol)]


# ----------------------------------------------------------------------------- detections / masks
def get_detections(args, cams):
    if args.detections and os.path.exists(args.detections):
        print(f"[det] using cached detections: {args.detections}")
        return json.load(open(args.detections))
    if not (args.rf_key and args.rf_project and args.rf_version):
        raise SystemExit("No detections file found. Give --rf-key/--rf-project/--rf-version "
                         "or a --detections JSON.")
    from roboflow import Roboflow
    #model = (Roboflow(api_key=args.rf_key).workspace()
    #         .project(args.rf_project).version(int(args.rf_version)).model)
    v = Roboflow(api_key=args.rf_key).workspace().project(args.rf_project).version(int(args.rf_version))
    model = v.model
    if model is None:
        models_dict = v.models()
        # pick the first available trained model endpoint
        model = next(iter(models_dict.values())) if isinstance(models_dict, dict) else models_dict[0]

    out = {}
    for i, cam in enumerate(cams):
        path = os.path.join(args.root, cam.path)
        preds = model.predict(path, confidence=args.conf).json()["predictions"]
        lst = []
        for p in preds:
            d = {"class": p["class"], "conf": p.get("confidence", 1.0),
                 "box": [p["x"] - p["width"] / 2, p["y"] - p["height"] / 2,
                         p["x"] + p["width"] / 2, p["y"] + p["height"] / 2]}
            if "points" in p:  # instance-segmentation model
                d["points"] = p["points"]
            lst.append(d)
        out[cam.path] = lst
        print(f"[det] {i + 1}/{len(cams)} {cam.path}: {len(lst)} detections", end="\r")
    print()
    save = args.detections or "detections_cache.json"
    json.dump(out, open(save, "w"))
    print(f"[det] saved detections to {save}")
    return out


def box_fill(m, box):
    H, W = m.shape
    x0, y0, x1, y1 = box
    m[max(0, int(y0)):min(H, int(y1)), max(0, int(x0)):min(W, int(x1))] = 1


def build_masks(dets, W, H, img_path, sam, erode):
    masks, sam_boxes, sam_ids = {}, [], []
    for i, d in enumerate(dets):
        m = masks.setdefault(d["class"], np.zeros((H, W), np.uint8))
        if d.get("points"):
            pts = np.array([[p["x"], p["y"]] for p in d["points"]], np.float64)
            cv2.fillPoly(m, [np.round(pts).astype(np.int32)], 1)
        elif sam is not None:
            sam_boxes.append([float(b) for b in d["box"]])
            sam_ids.append(i)
        else:
            box_fill(m, d["box"])
    if sam is not None and sam_boxes:
        res = sam(img_path, bboxes=sam_boxes, verbose=False)[0]
        polys = res.masks.xy if res.masks is not None else []
        for k, i in enumerate(sam_ids):
            m = masks[dets[i]["class"]]
            if k < len(polys) and len(polys[k]) >= 3:
                cv2.fillPoly(m, [np.round(polys[k]).astype(np.int32)], 1)
            else:
                box_fill(m, dets[i]["box"])
    if erode != 0:  # erode > 0 shrinks (removes halos), erode < 0 dilates (absorbs small misalignment)
        k = abs(erode)
        kernel = np.ones((2 * k + 1, 2 * k + 1), np.uint8)
        for c in masks:
            masks[c] = cv2.erode(masks[c], kernel) if erode > 0 else cv2.dilate(masks[c], kernel)
    return masks


# ----------------------------------------------------------------------------- alignment check
def color_error(xyz, rgb, opacity, cams, args, n_frames=6):
    """Mean |photo colour - splat colour| at projected Gaussians. Lower = better aligned."""
    errs = []
    opaque = opacity > args.opaque
    for i in np.linspace(0, len(cams) - 1, min(n_frames, len(cams))).astype(int):
        cam = cams[i]
        img = cv2.imread(os.path.join(args.root, cam.path))
        if img is None:
            continue
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
        H, W = img.shape[:2]
        u, v, z, ok = project(xyz, cam)
        vis = visible_points(u, v, z, ok, opaque, cam, args.zcell, args.ztol)
        if len(vis) < 100:
            errs.append(1.0)
            continue
        px = np.clip((u[vis] * W / cam.w).astype(np.int64), 0, W - 1)
        py = np.clip((v[vis] * H / cam.h).astype(np.int64), 0, H - 1)
        errs.append(float(np.abs(img[py, px] - rgb[vis]).mean()))
    return float(np.mean(errs)) if errs else 1.0


# ----------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--splat", required=True)
    ap.add_argument("--out", default="voted")
    ap.add_argument("--dataparser", default=None, help="path to dataparser_transforms.json")
    ap.add_argument("--no-dataparser", action="store_true")
    ap.add_argument("--detections", default="detections_cache.json")
    ap.add_argument("--rf-key"), ap.add_argument("--rf-project"), ap.add_argument("--rf-version")
    ap.add_argument("--conf", type=int, default=40)
    ap.add_argument("--mask-mode", choices=["sam", "box"], default="sam")
    ap.add_argument("--sam-weights", default="sam_b.pt")
    ap.add_argument("--thresh", type=float, default=0.5, help="min fraction of views inside a mask")
    ap.add_argument("--min-seen", type=int, default=3, help="min number of views that see a Gaussian")
    ap.add_argument("--ztol", type=float, default=0.03, help="z-buffer relative depth tolerance")
    ap.add_argument("--zcell", type=int, default=6, help="z-buffer cell size in pixels")
    ap.add_argument("--opaque", type=float, default=0.3, help="opacity needed to occlude")
    ap.add_argument("--erode", type=int, default=0, help="shrink masks by N px (removes halos); negative dilates")
    ap.add_argument("--eps-frac", type=float, default=0.01, help="DBSCAN eps as fraction of scene size")
    ap.add_argument("--min-samples", type=int, default=15)
    ap.add_argument("--min-cluster", type=int, default=0,
                    help="fixed min size for extra instances; 0 = adaptive (second-frac x largest)")
    ap.add_argument("--abs-min", type=int, default=25, help="never keep an instance smaller than this")
    ap.add_argument("--second-frac", type=float, default=0.25,
                    help="extra instances of a class must be >= this fraction of its largest")
    ap.add_argument("--min-seed", type=int, default=300, help="relax the vote if fewer seeds than this")
    ap.add_argument("--relax-thresh", type=float, default=0.35)
    ap.add_argument("--grow-thresh", type=float, default=0.25,
                    help="grow instances into neighbours with at least this vote ratio (1 = off)")
    ap.add_argument("--grow-iters", type=int, default=2)
    ap.add_argument("--min-opacity", type=float, default=0.03)
    args = ap.parse_args()

    t0 = time.time()
    T = json.load(open(os.path.join(args.root, "transforms.json")))
    cams = [Cam(fr, T) for fr in T["frames"]]
    verts, xyz_raw, opacity, rgb = load_splat(args.splat)
    N = len(verts)
    print(f"[load] {N:,} Gaussians, {len(cams)} cameras")

    # --- frame alignment: splat frame -> transforms.json frame
    dp = None if args.no_dataparser else find_dataparser(args.dataparser)
    cand = {}
    if dp:
        cand["dataparser-inverse"] = to_colmap_frame(xyz_raw, dp)
        if "applied_transform" in T:  # ns-process-data frames are stored before this rotation
            A = np.array(T["applied_transform"], dtype=np.float64)[:, :3]
            cand["dataparser-inverse+applied"] = cand["dataparser-inverse"] @ A.T
    cand["as-is"] = xyz_raw
    if len(cand) > 1 and rgb is not None:
        scores = {k: color_error(x, rgb, opacity, cams, args) for k, x in cand.items()}
        print("[align] colour error (lower is better):",
              {k: round(s, 3) for k, s in scores.items()})
        mode = min(scores, key=scores.get)
        if scores[mode] > 0.15:
            print("  WARNING: no candidate frame lines up well with the photos (colour error > 0.15).")
    else:
        mode = next(iter(cand))
    xyz = cand[mode]
    print(f"[align] using '{mode}'" + (f" ({dp})" if mode.startswith("dataparser-inverse") else ""))

    # --- masks source
    dets = get_detections(args, cams)
    sam = None
    if args.mask_mode == "sam":
        from ultralytics import SAM
        sam = SAM(args.sam_weights)

    # --- voting
    opaque = opacity > args.opaque
    seen = np.zeros(N, np.float32)
    hits = {}
    for i, cam in enumerate(cams):
        img_path = os.path.join(args.root, cam.path)
        W, H = Image.open(img_path).size
        u, v, z, ok = project(xyz, cam)
        vis = visible_points(u, v, z, ok, opaque, cam, args.zcell, args.ztol)
        seen[vis] += 1
        d = dets.get(cam.path, [])
        if not d:
            continue
        masks = build_masks(d, W, H, img_path, sam, args.erode)
        px = np.clip((u[vis] * W / cam.w).astype(np.int64), 0, W - 1)
        py = np.clip((v[vis] * H / cam.h).astype(np.int64), 0, H - 1)
        for cls, m in masks.items():
            h = hits.setdefault(cls, np.zeros(N, np.float32))
            h[vis[m[py, px] > 0]] += 1
        print(f"[vote] {i + 1}/{len(cams)}  visible={len(vis):,}", end="\r")
    print()

    frac_seen = float((seen >= args.min_seen).mean())
    print(f"[check] {frac_seen:.0%} of Gaussians are seen in >= {args.min_seen} views")
    if frac_seen < 0.3:
        print("  WARNING: low. The splat and transforms.json are probably not aligned. "
              "Try --dataparser <path> or --no-dataparser, and check that transforms.json "
              "is the same one used for training.")
    if not hits:
        print("WARNING: no detections at all - nothing to vote with; every Gaussian is background.")

    # --- decide labels + split into instances (adaptive per class)
    # Fixed cutoffs fail on an undertrained or thinly covered splat: a small object
    # may get only ~50-100 strict votes. So, per class:
    #   1. seeds = strict vote (seen >= min_seen, ratio >= thresh); if too few, relax
    #      to (seen >= 2, ratio >= relax_thresh);
    #   2. DBSCAN the seeds; keep the largest cluster if >= abs_min, and any other
    #      cluster >= max(abs_min, second_frac * largest) (or the fixed --min-cluster);
    #   3. grow each kept cluster into neighbours within eps whose ratio >= grow_thresh.
    classes = list(hits)
    ratio = np.stack([hits[c] / np.maximum(seen, 1) for c in classes] or [np.zeros(N)], 1)
    best, bestv = ratio.argmax(1), ratio.max(1)

    lo, hi = np.percentile(xyz, 1, axis=0), np.percentile(xyz, 99, axis=0)
    eps = args.eps_frac * float(np.linalg.norm(hi - lo))
    labels = np.full(N, -1, np.int32)
    instances, report = [], {}
    n_views = {c: sum(any(x["class"] == c for x in v) for v in dets.values()) for c in classes}
    for ci, cls in enumerate(classes):
        rep = report.setdefault(cls, {"views_detected": n_views.get(cls, 0)})
        mine = best == ci
        idx = np.nonzero(mine & (seen >= args.min_seen) & (bestv >= args.thresh))[0]
        rep["strict_votes"] = int(len(idx))
        rep["relaxed"] = False
        if len(idx) < args.min_seed:
            idx2 = np.nonzero(mine & (seen >= 2) & (bestv >= args.relax_thresh))[0]
            if len(idx2) > len(idx):
                idx, rep["relaxed"] = idx2, True
        rep["seed_votes"] = int(len(idx))
        print(f"[class] {cls}: {rep['strict_votes']:,} strict votes, {len(idx):,} seeds"
              + (" (relaxed)" if rep["relaxed"] else "") + f", detected in {rep['views_detected']} views")
        rep["instances"] = []
        if len(idx) < args.abs_min:
            continue
        ms = int(min(args.min_samples, max(4, len(idx) // 20)))
        cl = DBSCAN(eps=eps, min_samples=ms).fit_predict(xyz[idx])
        groups = sorted(((int((cl == k).sum()), k) for k in set(cl) if k != -1), reverse=True)
        if not groups:
            continue
        cut = args.min_cluster if args.min_cluster > 0 else max(args.abs_min, int(args.second_frac * groups[0][0]))
        keep = [g for r, g in enumerate(groups) if (g[0] >= args.abs_min if r == 0 else g[0] >= cut)]
        cand = np.nonzero((labels < 0) & (ratio[:, ci] >= args.grow_thresh) & (seen >= 1))[0]
        nn = NearestNeighbors(radius=eps).fit(xyz[cand]) if len(cand) and args.grow_thresh < 1 else None
        for rank, (n, k) in enumerate(keep):
            gi = idx[cl == k]
            if nn is not None:
                for _ in range(args.grow_iters):
                    nb = nn.radius_neighbors(xyz[gi], return_distance=False)
                    add = cand[np.unique(np.concatenate(nb))] if len(nb) else cand[:0]
                    add = add[labels[add] < 0]
                    grown = np.union1d(gi, add)
                    if len(grown) == len(gi):
                        break
                    gi = grown
            iid = len(instances)
            labels[gi] = iid
            inst = {
                "id": iid, "class": cls, "name": f"{cls}_{rank}", "n_gaussians": int(len(gi)),
                "n_seed": n,
                "centroid_splat_frame": xyz_raw[gi].mean(0).tolist(),
                "bbox_splat_frame": [xyz_raw[gi].min(0).tolist(), xyz_raw[gi].max(0).tolist()],
                "centroid_transforms_frame": xyz[gi].mean(0).tolist(),
                "bbox_transforms_frame": [xyz[gi].min(0).tolist(), xyz[gi].max(0).tolist()],
            }
            instances.append(inst)
            rep["instances"].append({"name": inst["name"], "n_gaussians": inst["n_gaussians"], "n_seed": n})
    print(f"[instances] {len(instances)} found (DBSCAN eps={eps:.4f})")

    # --- write outputs (positions are written in the ORIGINAL splat frame)
    out = args.out
    os.makedirs(os.path.join(out, "objects"), exist_ok=True)

    def write(mask, path):
        PlyData([PlyElement.describe(verts[mask], "vertex")]).write(path)

    write(labels < 0, os.path.join(out, "background.ply"))
    # Keep only splats supported by several views and with non-trivial opacity.
    clean = (seen >= args.min_seen) & (opacity >= args.min_opacity)
    write(clean, os.path.join(out, "clean_scene.ply"))
    print(f"[clean] kept {clean.sum():,} / {len(clean):,} Gaussians")
    for inst in instances:
        write(labels == inst["id"], os.path.join(out, "objects", inst["name"] + ".ply"))

    dbg = verts.copy()
    palette = np.array([[1, 0, 0], [0, 0.6, 1], [0, 0.8, 0], [1, 0.8, 0],
                        [1, 0, 1], [0, 1, 1], [1, 0.5, 0], [0.5, 0.3, 1]])
    for inst in instances:
        m = labels == inst["id"]
        c = palette[inst["id"] % len(palette)]
        for ch in range(3):
            dbg[f"f_dc_{ch}"][m] = (c[ch] - 0.5) / SH_C0
        for name in dbg.dtype.names:
            if name.startswith("f_rest_"):
                dbg[name][m] = 0.0
    PlyData([PlyElement.describe(dbg, "vertex")]).write(os.path.join(out, "labeled_debug.ply"))

    np.save(os.path.join(out, "labels.npy"), labels)
    json.dump({"alignment": mode, "frac_seen": frac_seen, "instances": instances, "classes": report},
              open(os.path.join(out, "instances.json"), "w"), indent=2)
    for inst in instances:
        print(f"  {inst['name']}: {inst['n_gaussians']:,} Gaussians")
    print(f"[done] {time.time() - t0:.0f}s -> {out}/  (open labeled_debug.ply in SuperSplat)")


if __name__ == "__main__":
    main()