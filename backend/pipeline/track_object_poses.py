"""Track object poses in a fixed-camera video using world-space object Gaussians.

Inputs: video, notebook camera_calib.json and original per-object PLYs. The camera is fixed; the first tracked frame
must show objects at their reference poses. Use constant-frame-rate video.
For playback with the original PLYs apply delta_from_rest (4x4 row-major)."""
import argparse
import json
import os
import tempfile
from pathlib import Path

def object_reference(xyz, opaque):
    """Use the registration notebook's outlier-trimmed center and robust extent."""
    import numpy as np
    points = xyz[opaque] if opaque.sum() > 50 else xyz
    radius = np.linalg.norm(points - np.median(points, axis=0), axis=1)
    center = points[radius <= np.percentile(radius, 90)].mean(axis=0)
    lo, hi = np.percentile(points, [2, 98], axis=0)
    extent = float(np.linalg.norm(hi - lo))
    if extent <= 0:
        raise ValueError("Object has zero spatial extent")
    return center, extent


def track(args, frames_dir):
    VIDEO_PATH = str(args.video.resolve())
    START_S, END_S, STRIDE = args.start, args.end, args.stride
    NUM_POINTS = 3000
    TRACK_SCALE = 0.5
    SMOOTH_MIN_CUTOFF = 1.5
    SMOOTH_BETA = 1.0

    import json, math
    import numpy as np, cv2

    from scipy.spatial.transform import Rotation as Rot
    from scipy.spatial import cKDTree
    from plyfile import PlyData
    from tqdm.auto import tqdm

    calib = json.loads(args.calibration.read_text())
    W, H = calib["image_size_registered"]
    it_ = calib["intrinsics_registered"]
    K_REG = np.array([[it_["fx"], 0, it_["cx"]], [0, it_["fy"], it_["cy"]], [0, 0, 1.]])
    K1 = float(it_["k1"])
    C2W_CAM = np.array(calib["c2w_opencv"])
    W2C_CAM = np.linalg.inv(C2W_CAM)
    METERS_PER_UNIT = calib.get("meters_per_unit")
    VIDEO = VIDEO_PATH

    def project(Xw, c2w_cv, K, k1=0.0):
        w2c = np.linalg.inv(c2w_cv)
        Xc = Xw @ w2c[:3, :3].T + w2c[:3, 3]
        z = Xc[:, 2]; zs = np.maximum(z, 1e-6)
        x, y = Xc[:, 0] / zs, Xc[:, 1] / zs
        d = 1 + k1 * (x * x + y * y)
        return np.stack([K[0, 0] * x * d + K[0, 2], K[1, 1] * y * d + K[1, 2]], 1), z

    rng = np.random.default_rng(0)
    objs = []
    for path in args.objects:
        vertices = PlyData.read(str(path))["vertex"].data
        required = {"x", "y", "z", "opacity"}
        missing = sorted(required.difference(vertices.dtype.names or ()))
        if missing:
            raise ValueError(f"{path}: missing Gaussian PLY properties: {', '.join(missing)}")
        xyz = np.column_stack([vertices[key] for key in ("x", "y", "z")]).astype(float)
        opacity = vertices["opacity"]
        if not (np.isfinite(xyz).all() and np.isfinite(opacity).all()):
            raise ValueError(f"{path}: found nonfinite Gaussian attributes")
        if len(xyz) < 21:
            raise ValueError(f"{path}: too few Gaussians to initialize a projected box")
        # Compare opacity logits against logit(0.3), as in notebook registration.
        opaque = opacity > np.log(0.3 / 0.7)
        center, extent = object_reference(xyz, opaque)
        rest = np.eye(4)
        rest[:3, 3] = center
        pool = np.flatnonzero(opaque) if opaque.sum() > 200 else np.arange(len(xyz))
        idx = rng.choice(pool, min(NUM_POINTS, len(pool)), replace=False)
        objs.append(dict(id=path.stem, P=xyz[idx] - center, ext=extent, rest=rest))

    # 1. Extract frames in the time window
    cap = cv2.VideoCapture(VIDEO)
    assert cap.isOpened(), f"Could not open {VIDEO}"
    FPS = cap.get(cv2.CAP_PROP_FPS)
    if not np.isfinite(FPS) or FPS <= 0:
        raise ValueError("Video has no valid frame rate")
    n_total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if END_S is None:
        END_S = (n_total - 1) / FPS
    f0, f1 = int(round(START_S * FPS)), min(int(round(END_S * FPS)), n_total - 1)
    want = set(range(f0, f1 + 1, STRIDE))

    FRAMES_DIR = frames_dir

    cap.set(cv2.CAP_PROP_POS_FRAMES, f0)
    frame_ids, k = [], 0
    for fi in range(f0, f1 + 1):
        if not cap.grab(): break
        if fi in want:
            ok, fr = cap.retrieve()
            if not ok: continue
            fr = cv2.resize(fr, (W, H), interpolation=cv2.INTER_AREA)     # same size the camera was calibrated at
            if not cv2.imwrite(str(FRAMES_DIR / f"{k:05d}.jpg"), fr, [cv2.IMWRITE_JPEG_QUALITY, 95]):
                raise OSError("Could not save tracking frame")
            frame_ids.append(fi); k += 1
    cap.release()
    if not frame_ids:
        raise ValueError("No video frames decoded in this time window.")
    NF = len(frame_ids); TIMES = np.array(frame_ids) / FPS
    print(f"{NF} frames, {TIMES[0]:.2f}s to {TIMES[-1]:.2f}s at {FPS / STRIDE:.1f} fps effective")
    TW, TH = round(W * TRACK_SCALE), round(H * TRACK_SCALE)
    KT = K_REG.copy(); KT[0] *= TW / W; KT[1] *= TH / H          # intrinsics at tracking resolution

    # 2. Initial boxes: project each object's rest-pose Gaussians into the camera
    for o in objs:
        Xw = o["P"] @ o["rest"][:3, :3].T + o["rest"][:3, 3]
        uv, z = project(Xw, C2W_CAM, K_REG, K1)
        ok = (z > 0) & (uv[:, 0] > -50) & (uv[:, 0] < W + 50) & (uv[:, 1] > -50) & (uv[:, 1] < H + 50)
        assert ok.sum() > 20, f"{o['id']} does not project into the camera view. Check the calibration."
        lo, hi = np.percentile(uv[ok], [2, 98], axis=0); pad = 0.1 * (hi - lo)
        o["box"] = np.clip(np.r_[lo - pad, hi + pad], [0, 0, 0, 0], [W - 1, H - 1, W - 1, H - 1]).astype(np.float32)
        o["center_px"] = np.median(uv[ok], axis=0).astype(np.float32)
        print(f"{o['id']}: box {o['box'].round(0)}")

    # Optical flow and pose estimation
    def project_cam(Xw):
        uv, z = project(Xw, C2W_CAM, KT, K1)
        return uv, z

    def visible_np(uv, z, h, w, ext, cell=6):
        ix = np.clip((uv[:, 0] / cell).astype(int), 0, (w - 1) // cell)
        iy = np.clip((uv[:, 1] / cell).astype(int), 0, (h - 1) // cell)
        nx = (w - 1) // cell + 1; ny = (h - 1) // cell + 1
        idx = iy * nx + ix
        zb = np.full(nx * ny, np.inf); np.minimum.at(zb, idx, z)
        return (z > 0) & (z <= zb[idx] + 0.12 * ext)       # hide back-facing points of the same object

    class OneEuro:
        def __init__(self, mincutoff, beta, dcutoff=1.0):
            self.mc, self.beta, self.dc = mincutoff, beta, dcutoff; self.x = None
        @staticmethod
        def _a(dt, c): return 1.0 / (1.0 + (1.0 / (2 * np.pi * c)) / dt)
        def __call__(self, x, t):
            if self.x is None: self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t; return x
            dt = max(t - self.t, 1e-6)
            self.dx = self._a(dt, self.dc) * ((x - self.x) / dt) + (1 - self._a(dt, self.dc)) * self.dx
            a = self._a(dt, self.mc + self.beta * np.linalg.norm(self.dx))
            self.x = a * x + (1 - a) * self.x; self.t = t
            return self.x

    def smooth_sequence(poses, times, ext):
        ft, fq = OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA), OneEuro(SMOOTH_MIN_CUTOFF, SMOOTH_BETA)
        out, qprev = [], None
        for T, tm in zip(poses, times):
            q = Rot.from_matrix(T[:3, :3]).as_quat()
            if qprev is not None and q @ qprev < 0: q = -q
            qprev = q
            tf = ft(T[:3, 3] / ext, tm) * ext
            qf = fq(q, tm); qf = qf / np.linalg.norm(qf)
            M = np.eye(4); M[:3, :3] = Rot.from_quat(qf).as_matrix(); M[:3, 3] = tf; out.append(M)
        return np.array(out)

    KT_CV = np.array(KT, dtype=np.float64)
    DIST_COEFFS = np.array([float(K1), 0.0, 0.0, 0.0], dtype=np.float64)

    def _projected_mask(uv, h, w, pad=10):
        """Builds a binary mask of the object's 2D silhouette from its projected 3D points."""
        mask = np.zeros((h, w), dtype=np.uint8)
        valid = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        if np.sum(valid) < 6:
            return mask
        hull = cv2.convexHull(uv[valid].astype(np.float32).reshape(-1, 1, 2))
        cv2.fillConvexPoly(mask, np.int32(hull), 255)
        if pad > 0:
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            mask = cv2.dilate(mask, k)
        return mask

    def track_one_pnp(P_local, ext, prev_gray, curr_gray, R_prev, t_prev):
        """
        Mask-free 6DoF tracker: projects R_prev/t_prev to build a local search mask,
        tracks 2D corners via Lucas-Kanade optical flow, and solves 6DoF with solvePnPRansac.
        Returns (R_curr, t_curr, ok_flag, inlier_ratio).
        """
        h, w = prev_gray.shape
        P_world_prev = (P_local @ R_prev.T) + t_prev
        uv_prev_all, z_prev = project_cam(P_world_prev)

        # Keep only front-facing visible Gaussians so corners don't match back-side points
        vis = visible_np(uv_prev_all, z_prev, h, w, ext)
        if np.sum(vis) < 10:
            return R_prev, t_prev, False, 0.0

        P_local_vis = P_local[vis]
        uv_prev_vis = uv_prev_all[vis]
        proj_mask = _projected_mask(uv_prev_vis, h, w, pad=8)

        # Detect corners inside the projected object region
        pts_2d_prev = cv2.goodFeaturesToTrack(
            prev_gray,
            maxCorners=180,
            qualityLevel=0.01,
            minDistance=4,
            mask=proj_mask,
        )
        if pts_2d_prev is None or len(pts_2d_prev) < 6:
            return R_prev, t_prev, False, 0.0

        pts_2d_prev = pts_2d_prev.reshape(-1, 2)

        # Match each 2D corner to its nearest visible 3D Gaussian (< 5 px)
        dists, nn_idx = cKDTree(uv_prev_vis).query(pts_2d_prev)
        valid = dists < 5.0
        pts_2d_prev = pts_2d_prev[valid]
        pts_3d_matched = P_local_vis[nn_idx[valid]]
        if len(pts_2d_prev) < 6:
            return R_prev, t_prev, False, 0.0

        # Track corners to curr_gray via Lucas-Kanade Optical Flow
        pts_2d_curr, status, _ = cv2.calcOpticalFlowPyrLK(
            prev_gray,
            curr_gray,
            pts_2d_prev.astype(np.float32),
            None,
            winSize=(21, 21),
            maxLevel=3,
        )
        if status is None or pts_2d_curr is None:
            return R_prev, t_prev, False, 0.0
        good = status.ravel() == 1
        pts_2d_curr = pts_2d_curr[good].astype(np.float64)
        pts_3d_matched = pts_3d_matched[good].astype(np.float64)
        if len(pts_2d_curr) < 6:
            return R_prev, t_prev, False, 0.0

        # Initialize PnP with previous object-to-camera pose
        T_w_prev = np.eye(4)
        T_w_prev[:3, :3], T_w_prev[:3, 3] = R_prev, t_prev
        T_c_prev = W2C_CAM @ T_w_prev
        rvec_init, _ = cv2.Rodrigues(T_c_prev[:3, :3])
        tvec_init = T_c_prev[:3, 3].reshape(3, 1)

        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            objectPoints=pts_3d_matched,
            imagePoints=pts_2d_curr,
            cameraMatrix=KT_CV,
            distCoeffs=DIST_COEFFS,
            rvec=rvec_init,
            tvec=tvec_init,
            useExtrinsicGuess=True,
            iterationsCount=100,
            reprojectionError=3.0,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not ok or inliers is None or len(inliers) < 6:
            return R_prev, t_prev, False, 0.0

        R_cam, _ = cv2.Rodrigues(rvec)
        T_obj2cam = np.eye(4)
        T_obj2cam[:3, :3] = R_cam
        T_obj2cam[:3, 3] = tvec.ravel()

        T_obj2world = C2W_CAM @ T_obj2cam
        inlier_ratio = float(len(inliers)) / len(pts_2d_curr)
        return T_obj2world[:3, :3], T_obj2world[:3, 3], True, inlier_ratio

    # Track each sampled frame
    state = [dict(R=o["rest"][:3, :3].copy(), t=o["rest"][:3, 3].copy(), vel=np.zeros(3), held=0) for o in objs]
    raw = [np.zeros((NF, 4, 4)) for _ in objs]
    loss = [np.zeros(NF) for _ in objs]; trk = [np.zeros(NF, bool) for _ in objs]; area = [np.zeros(NF) for _ in objs]

    prev_gray = None

    for k in tqdm(range(NF), desc="tracking"):
        img_bgr = cv2.imread(str(FRAMES_DIR / f"{k:05d}.jpg"))
        img_small = cv2.resize(img_bgr, (TW, TH), interpolation=cv2.INTER_AREA)
        curr_gray = cv2.cvtColor(img_small, cv2.COLOR_BGR2GRAY)

        for i, o in enumerate(objs):
            s = state[i]
            if k == 0:
                ok_, g = True, 0.0
            else:
                R, t, ok_, inlier_ratio = track_one_pnp(
                    P_local=o["P"],
                    ext=o["ext"],
                    prev_gray=prev_gray,
                    curr_gray=curr_gray,
                    R_prev=s["R"],
                    t_prev=s["t"],
                )
                if ok_:
                    g = 1.0 - inlier_ratio
                    s["vel"] = t - s["t"]; s["R"], s["t"] = R, t; s["held"] = 0
                else:
                    g = np.nan; s["held"] += 1; s["vel"] = np.zeros(3)

            T = np.eye(4); T[:3, :3], T[:3, 3] = s["R"], s["t"]
            raw[i][k] = T; loss[i][k] = g; trk[i][k] = ok_; area[i][k] = 0.0

        prev_gray = curr_gray

    smooth = [smooth_sequence(raw[i], TIMES, objs[i]["ext"]) for i in range(len(objs))]
    for i, o in enumerate(objs):
        moved = np.linalg.norm(raw[i][-1][:3, 3] - raw[i][0][:3, 3]) / o["ext"]
        rot = math.degrees(Rot.from_matrix(raw[i][0][:3, :3].T @ raw[i][-1][:3, :3]).magnitude())
        print(f"{o['id']}: moved {moved:.2f} object-extents, rotated {rot:.0f} deg, tracked OK in {trk[i].mean() * 100:.0f}% of frames")

    # Serialize transforms in the notebook viewer convention.
    def flat(M): return [float(v) for v in np.asarray(M).reshape(-1)]
    frames_out = []
    for k in range(NF):
        entry = {"k": k, "t": float(TIMES[k]), "video_frame": int(frame_ids[k]), "objects": {}}
        for i, o in enumerate(objs):
            delta = smooth[i][k] @ np.linalg.inv(o["rest"])
            entry["objects"][o["id"]] = {
                "pose": flat(smooth[i][k]), "pose_raw": flat(raw[i][k]), "delta_from_rest": flat(delta),
                "loss": None if np.isnan(loss[i][k]) else float(loss[i][k]), "tracking": bool(trk[i][k]), "mask_area": float(area[i][k])}
        frames_out.append(entry)
    out = {"meta": {"video": VIDEO, "start_s": START_S, "end_s": END_S, "stride": STRIDE, "fps_effective": FPS / STRIDE,
                    "frame_size": [W, H], "frame": "splat", "meters_per_unit": METERS_PER_UNIT,
                    "pose_convention": "4x4 row-major; maps recentered object PLY -> splat frame",
                    "delta_convention": "pose @ inv(rest_pose); apply to the original (non-recentered) object PLY",
                    "rest_poses": {o["id"]: flat(o["rest"]) for o in objs}},
           "frames": frames_out}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--calibration", required=True, type=Path, help="Notebook camera_calib.json")
    parser.add_argument("--output", type=Path, default=Path("pose.json"))
    parser.add_argument("--start", type=float, default=0, help="Start time in seconds, with objects at rest")
    parser.add_argument("--end", type=float, help="End time in seconds (default: last frame)")
    parser.add_argument("--stride", type=int, default=2)
    parser.add_argument("--objects", required=True, type=Path, nargs="+", help="Original world-space object PLY files; filename stems are object IDs")
    args = parser.parse_args()
    if args.start < 0 or (args.end is not None and args.end < args.start) or args.stride < 1:
        parser.error("Invalid time window or stride")
    if len({p.stem for p in args.objects}) != len(args.objects):
        parser.error("Each object needs a unique filename stem.")
    inputs = [args.video, args.calibration, *args.objects]
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("Output must be distinct from every input.")
    for path in inputs:
        if not path.is_file():
            parser.error(f"Missing input: {path}")
    with tempfile.TemporaryDirectory(prefix="pose_frames_") as work:
        result = track(args, Path(work))
    args.output.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=args.output.parent, delete=False) as f:
        try:
            json.dump(result, f, allow_nan=False)
            f.close()
            os.replace(f.name, args.output)
        finally:
            Path(f.name).unlink(missing_ok=True)
    print(f"Wrote {len(result['frames'])} frames to {args.output}")

if __name__ == "__main__":
    main()