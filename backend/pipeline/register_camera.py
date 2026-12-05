#!/usr/bin/env python3
"""register_camera.py -- put the live camera into the splat frame and get metric scale from the AprilTag.

Port of notebooks/camera_registration.ipynb, but faster and without a second full SfM: the new frames
(the still tail of the scan video, or a few webcam frames) are registered into the COLMAP model that
ns-process-data already built, so only new-vs-old pairs are matched.

  1. COLMAP: extract features for the new frames, match them against every training image, register
     them into proc/colmap/sparse/0 (image_registrator). Frames with the training image size reuse
     the training camera's intrinsics; other sizes get their own camera and focal length.
  2. Similarity (Umeyama + RANSAC) from the COLMAP frame to the splat frame, fitted on the training
     camera centres. The splat-frame training poses are picked between two conventions
     (with / without transforms.json's applied_transform) by projecting the splat into the photos.
  3. Live camera pose = mean of the registered new frames' poses, pushed into the splat frame.
  4. Metric scale: tag size via PnP vs. the sparse plane around the tag (notebook step 6).
  5. Write camera_calib.json (+ calib_overlay.jpg for a visual check).

Exit codes: 0 ok (meters_per_unit may be null if the tag was not found), 2 no frame registered.
"""
import argparse
import glob
import json
import math
import os
import shutil
import subprocess

import cv2
import numpy as np
from plyfile import PlyData

GL2CV = np.diag([1., -1., -1., 1.])
SH_C0 = 0.28209479177387814


def sh(cmd):
    print("$", " ".join(cmd), flush=True)
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode:
        raise RuntimeError(f"{cmd[0:2]} failed:\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}")
    return r.stdout


# notebooks/camera_registration.ipynb, cell "Helpers"
def umeyama(X, Y):
    n = len(X)
    mx, my = X.mean(0), Y.mean(0)
    Xc, Yc = X - mx, Y - my
    U, D, Vt = np.linalg.svd(Yc.T @ Xc / n)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = (D * np.diag(S)).sum() / ((Xc ** 2).sum() / n)
    return s, R, my - s * R @ mx


def umeyama_ransac(X, Y, iters=3000, thr_frac=0.03, seed=0):
    rng = np.random.default_rng(seed)
    thr = thr_frac * np.sqrt(((Y - Y.mean(0)) ** 2).sum(1).mean())
    best = None
    for _ in range(iters):
        idx = rng.choice(len(X), min(4, len(X)), replace=False)
        with np.errstate(all="ignore"):
            s, R, t = umeyama(X[idx], Y[idx])
        if not np.isfinite(s) or s <= 0:
            continue
        inl = np.linalg.norm(Y - (s * (X @ R.T) + t), axis=1) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None:
        raise RuntimeError("RANSAC found no similarity transform")
    s, R, t = umeyama(X[best], Y[best])
    res = np.linalg.norm(Y - (s * (X @ R.T) + t), axis=1)
    return s, R, t, res < thr, res


def rot_deg(Ra, Rb):
    return math.degrees(math.acos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))


def fit_plane(P, iters=500, thr_frac=0.02, seed=0):
    rng = np.random.default_rng(seed)
    thr = thr_frac * np.median(np.abs(P[:, 2]))
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-12:
            continue
        inl = np.abs((P - a) @ (n / nn)) < thr
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    c0 = Q.mean(0)
    n = np.linalg.svd(Q - c0)[2][-1]
    return n, float(n @ c0), best


def cam_K_dist(cam):
    """pycolmap camera -> K (3x3), OpenCV dist coeffs, dict of intrinsics."""
    m, p = cam.model.name if hasattr(cam.model, "name") else str(cam.model), [float(x) for x in cam.params]
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL"):
        fx = fy = p[0]
        cx, cy = p[1], p[2]
        k = p[3:] + [0.0] * (2 - len(p[3:]))
        dist = np.array([k[0], k[1], 0, 0.])
    elif m in ("PINHOLE", "OPENCV", "FULL_OPENCV"):
        fx, fy, cx, cy = p[:4]
        d = p[4:8] + [0.0] * (4 - len(p[4:8]))
        dist = np.array(d)
    else:
        raise ValueError(f"unsupported camera model {m}")
    K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.]])
    return K, dist, {"model": m, "fx": fx, "fy": fy, "cx": cx, "cy": cy,
                     "k1": float(dist[0]), "k2": float(dist[1]), "p1": float(dist[2]), "p2": float(dist[3])}


def c2w_of(im):
    c = im.cam_from_world
    c = c() if callable(c) else c
    M = np.eye(4)
    M[:3, :] = c.matrix()
    return np.linalg.inv(M)


def project(X, c2w_cv, K, dist=None):
    w2c = np.linalg.inv(c2w_cv)
    Xc = X @ w2c[:3, :3].T + w2c[:3, 3]
    z = Xc[:, 2]
    ok = z > 1e-6
    uv = np.full((len(X), 2), -1.0)
    if ok.any():
        r = cv2.projectPoints(Xc[ok].reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K,
                              dist if dist is not None else np.zeros(4))[0].reshape(-1, 2)
        uv[ok] = r
    return uv, z


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--proc", required=True, help="ns-process-data output (transforms.json, images/, colmap/)")
    ap.add_argument("--splat-dir", required=True, help="splat.ply + dataparser_transforms.json")
    ap.add_argument("--frames", required=True, help="folder of new frames from the live camera position")
    ap.add_argument("--out", required=True, help="camera_calib.json path")
    ap.add_argument("--work", default="/tmp/register")
    ap.add_argument("--tag-size", type=float, default=0.1, help="black square side, meters")
    ap.add_argument("--tag-dict", default="DICT_APRILTAG_36h11")
    ap.add_argument("--tag-id", type=int, default=-1, help="-1 = any id")
    ap.add_argument("--source", default="", help="free text stored in the json (e.g. video tail 31.2-34.0 s)")
    a = ap.parse_args()

    import pycolmap

    W = a.work
    shutil.rmtree(W, ignore_errors=True)
    os.makedirs(f"{W}/images")
    model0 = glob.glob(f"{a.proc}/colmap/sparse/0")[0]
    rec0 = pycolmap.Reconstruction(model0)
    tcam = rec0.cameras[next(iter(rec0.cameras))]
    tw, th = int(tcam.width), int(tcam.height)

    # ---- 1. images: training (symlinks) + new frames, resized to the training size when the aspect matches
    for p in glob.glob(f"{a.proc}/images/*"):
        os.symlink(os.path.abspath(p), f"{W}/images/{os.path.basename(p)}")
    new = []
    same_cam = True
    for i, p in enumerate(sorted(glob.glob(f"{a.frames}/*"))):
        img = cv2.imread(p)
        if img is None:
            continue
        h, w = img.shape[:2]
        if abs(w / h - tw / th) < 0.01:
            img = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
        else:
            same_cam = False
            sc = min(1.0, 1920 / max(h, w))
            img = cv2.resize(img, (round(w * sc), round(h * sc)), interpolation=cv2.INTER_AREA)
        n = f"calib_{i:03d}.jpg"
        cv2.imwrite(f"{W}/images/{n}", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        new.append(n)
    if not new:
        raise SystemExit("no frames given")
    calib_size = cv2.imread(f"{W}/images/{new[0]}").shape[1::-1]
    print(f"[reg] {len(new)} new frames at {calib_size}, training images {tw}x{th}, same camera: {same_cam}")

    # ---- 2. COLMAP: features for the new frames, new-vs-all matches, register into the existing model
    db = f"{W}/database.db"
    shutil.copy(f"{a.proc}/colmap/database.db", db)
    open(f"{W}/new.txt", "w").write("\n".join(new) + "\n")
    cmodel = tcam.model.name if hasattr(tcam.model, "name") else str(tcam.model)
    fe = ["colmap", "feature_extractor", "--database_path", db, "--image_path", f"{W}/images",
          "--image_list_path", f"{W}/new.txt", "--ImageReader.single_camera", "1", "--SiftExtraction.use_gpu", "0"]
    if same_cam:
        fe += ["--ImageReader.camera_model", cmodel,
               "--ImageReader.camera_params", ",".join(f"{x:.8f}" for x in tcam.params)]
    else:
        fe += ["--ImageReader.camera_model", "SIMPLE_RADIAL"]
    sh(fe)
    old = sorted(im.name for im in rec0.images.values())
    pairs = [(n, o) for n in new for o in old] + [(new[i], new[j]) for i in range(len(new)) for j in range(i + 1, len(new))]
    open(f"{W}/pairs.txt", "w").write("".join(f"{x} {y}\n" for x, y in pairs))
    sh(["colmap", "matches_importer", "--database_path", db, "--match_list_path", f"{W}/pairs.txt",
        "--match_type", "pairs", "--SiftMatching.use_gpu", "0"])
    os.makedirs(f"{W}/reg")
    sh(["colmap", "image_registrator", "--database_path", db, "--input_path", model0, "--output_path", f"{W}/reg"])
    rec = pycolmap.Reconstruction(f"{W}/reg")
    by_name = {im.name: im for im in rec.images.values()}
    new_reg = [n for n in new if n in by_name and (not hasattr(by_name[n], "registered") or by_name[n].registered)]
    print(f"[reg] registered {len(new_reg)}/{len(new)} new frames")
    if not new_reg:
        print("ERROR: no live-camera frame registered into the scan. Check that the camera sees the same scene.")
        raise SystemExit(2)

    # notebooks/camera_registration.ipynb, cells "1. Load transforms", "5. Align the SfM frame to the splat frame"
    # ---- 3. splat-frame poses of the training cameras (choose the convention that matches the photos)
    tj = json.load(open(f"{a.proc}/transforms.json"))
    dp = json.load(open(f"{a.splat_dir}/dataparser_transforms.json"))
    DP = np.eye(4)
    DP[:3] = np.array(dp["transform"])
    S = float(dp["scale"])
    A4 = np.eye(4)
    if "applied_transform" in tj:
        A4[:3] = np.array(tj["applied_transform"])
    v = PlyData.read(f"{a.splat_dir}/splat.ply")["vertex"]
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    op = 1 / (1 + np.exp(-np.asarray(v["opacity"], np.float64)))
    rgb = np.clip(0.5 + SH_C0 * np.stack([v["f_dc_0"], v["f_dc_1"], v["f_dc_2"]], 1), 0, 1)
    keep = op > 0.5
    sub = np.nonzero(keep)[0]
    sub = sub[np.random.default_rng(0).choice(len(sub), min(len(sub), 80000), replace=False)]
    Kt, dt, _ = cam_K_dist(tcam)

    def splat_pose(c2w_gl, conv):
        P = DP @ (np.linalg.inv(A4) if conv == "applied" else np.eye(4)) @ np.array(c2w_gl, np.float64)
        P[:3, 3] *= S
        return P @ GL2CV

    def colour_err(conv):
        errs = []
        for fr in tj["frames"][:: max(1, len(tj["frames"]) // 6)]:
            img = cv2.imread(os.path.join(a.proc, fr["file_path"]))
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB).astype(np.float32) / 255
            h, w = img.shape[:2]
            uv, z = project(xyz[sub], splat_pose(fr["transform_matrix"], conv), Kt * [[w / tw], [h / th], [1]], dt)
            ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            if ok.sum() < 100:
                errs.append(1.0)
                continue
            errs.append(float(np.abs(img[uv[ok, 1].astype(int), uv[ok, 0].astype(int)] - rgb[sub][ok]).mean()))
        return float(np.mean(errs)) if errs else 1.0

    errs = {c: colour_err(c) for c in ("plain", "applied")}
    conv = min(errs, key=errs.get)
    print(f"[align] training-pose convention colour error {errs} -> {conv}")

    name_of = lambda fp: os.path.basename(fp)
    train = {name_of(fr["file_path"]): splat_pose(fr["transform_matrix"], conv) for fr in tj["frames"]}
    common = [n for n in train if n in by_name]
    src = np.array([c2w_of(by_name[n])[:3, 3] for n in common])
    dst = np.array([train[n][:3, 3] for n in common])
    s_al, R_al, t_al, inl, res = umeyama_ransac(src, dst)
    rot_err = [rot_deg(R_al @ c2w_of(by_name[n])[:3, :3], train[n][:3, :3]) for n, ok in zip(common, inl) if ok]
    spread = np.sqrt(((dst - dst.mean(0)) ** 2).sum(1).mean())
    warn = []
    print(f"[align] inliers {inl.sum()}/{len(inl)}, centre residual {100 * res[inl].mean() / spread:.2f}% of spread, "
          f"rotation error {np.mean(rot_err):.2f} deg")
    if inl.mean() < 0.7 or np.mean(rot_err) > 3:
        warn.append("weak COLMAP-to-splat alignment")

    def to_splat(c2w):
        out = np.eye(4)
        out[:3, :3] = R_al @ c2w[:3, :3]
        out[:3, 3] = s_al * R_al @ c2w[:3, 3] + t_al
        return out

    from scipy.spatial.transform import Rotation as Rot
    poses = [to_splat(c2w_of(by_name[n])) for n in new_reg]
    C2W = np.eye(4)
    C2W[:3, :3] = Rot.from_matrix(np.array([p[:3, :3] for p in poses])).mean().as_matrix()
    C2W[:3, 3] = np.mean([p[:3, 3] for p in poses], 0)
    rot_spread = max(rot_deg(C2W[:3, :3], p[:3, :3]) for p in poses)
    if rot_spread > 1.0:
        warn.append(f"camera moved {rot_spread:.1f}° during calibration")
    ccam = rec.cameras[by_name[new_reg[0]].camera_id]
    K, dist, intr = cam_K_dist(ccam)

    # notebooks/camera_registration.ipynb, cell "6. Metric scale from the tag"
    # ---- 4. metric scale from the tag
    aruco = cv2.aruco
    det = aruco.ArucoDetector(aruco.getPredefinedDictionary(getattr(aruco, a.tag_dict)), aruco.DetectorParameters())
    half = a.tag_size / 2
    OBJ = np.array([[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]], np.float64)
    per, tag_ids = [], set()
    for n in new_reg:
        img = cv2.imread(f"{W}/images/{n}")
        corners, ids, _ = det.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY))
        if ids is None:
            continue
        cs = [c.reshape(4, 2).astype(np.float64) + 0.5 for c, i in zip(corners, ids.flatten())
              if a.tag_id < 0 or int(i) == a.tag_id]
        tag_ids |= {int(i) for i in ids.flatten()}
        if not cs:
            continue
        c = cs[0]
        und = cv2.undistortPoints(c.reshape(-1, 1, 2), K, dist).reshape(4, 2)
        ok, rvec, tvec = cv2.solvePnP(OBJ, und.reshape(4, 1, 2), np.eye(3), None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        im = by_name[n]
        w2c = np.linalg.inv(c2w_of(im))
        ctr = c.mean(0)
        r = np.linalg.norm(c - ctr, axis=1).mean()
        has = lambda p: p.has_point3D() if callable(p.has_point3D) else p.has_point3D
        P3 = [rec.points3D[p.point3D_id].xyz for p in im.points2D
              if has(p) and 1.2 * r < np.linalg.norm(np.asarray(p.xy) - ctr) < 4 * r]
        if len(P3) < 8:
            continue
        Pc = np.array(P3) @ w2c[:3, :3].T + w2c[:3, 3]
        nrm, d, pin = fit_plane(Pc)
        cn = cv2.undistortPoints(ctr.reshape(1, 1, 2), K, dist).reshape(2)
        z_sfm = d / (nrm @ np.array([cn[0], cn[1], 1.0]))
        if z_sfm <= 0:
            continue
        per.append({"m_per_sfm": float(tvec[2]) / z_sfm, "name": n,
                    "corners_cam_m": (cv2.Rodrigues(rvec)[0] @ OBJ.T).T + tvec.reshape(3)})
    m_per_unit, tag = None, None
    if per:
        ms = np.array([p["m_per_sfm"] for p in per])
        m_sfm = float(np.median(ms))
        m_per_unit = m_sfm / s_al
        cs = []
        for p in per:
            Xw = (c2w_of(by_name[p["name"]]) @ np.c_[p["corners_cam_m"] / m_sfm, np.ones(4)].T).T[:, :3]
            cs.append(s_al * Xw @ R_al.T + t_al)
        tag = {"size_m": a.tag_size, "dict": a.tag_dict, "ids_seen": sorted(tag_ids), "frames": len(per),
               "scale_spread_pct": float(100 * ms.std() / ms.mean()),
               "corners_splat": np.median(np.array(cs), 0).tolist()}
        print(f"[tag] {len(per)} frames, meters per splat unit {m_per_unit:.5f} (spread {tag['scale_spread_pct']:.1f}%)")
    else:
        warn.append("no AprilTag, no metric scale")

    # notebooks/camera_registration.ipynb, cell "7. Write camera_calib.json"
    # ---- 5. write calib + overlay
    calib = {
        "frame": "splat (nerfstudio dataparser output frame)",
        "image_size_registered": list(calib_size),
        "camera_model": intr["model"],
        "intrinsics_registered": intr,
        "c2w_opencv": C2W.tolist(),
        "c2w_opengl": (C2W @ GL2CV).tolist(),
        "meters_per_unit": m_per_unit,
        "tag": tag,
        "source": a.source,
        "registration": {"frames_registered": len(new_reg), "frames_total": len(new), "pose_convention": conv,
                         "sfm_to_splat_scale": s_al, "train_inliers": int(inl.sum()), "train_total": int(len(inl)),
                         "center_residual_pct": float(100 * res[inl].mean() / spread),
                         "rot_err_deg_mean": float(np.mean(rot_err)), "live_rot_spread_deg": rot_spread},
        "warnings": warn,
        "notes": "Intrinsics are for image_size_registered. If the live stream has another size with the same "
                 "aspect, scale fx, fy, cx, cy by live_width / registered_width; a different aspect means a crop, "
                 "so recalibrate with calibrate(frames).",
    }
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(calib, open(a.out, "w"), indent=2)
    img = cv2.imread(f"{W}/images/{new_reg[0]}")
    h, w = img.shape[:2]
    uv, z = project(xyz[sub], C2W, K, dist)
    ok = (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    for (x, y), c in zip(uv[ok][::3].astype(int), (rgb[sub][ok][::3] * 255).astype(int)):
        cv2.circle(img, (int(x), int(y)), 1, (int(c[2]), int(c[1]), int(c[0])), -1)
    cv2.imwrite(os.path.join(os.path.dirname(os.path.abspath(a.out)), "calib_overlay.jpg"), img)
    for x in warn:
        print("WARNING:", x)
    print(f"[done] {a.out}")


if __name__ == "__main__":
    main()
