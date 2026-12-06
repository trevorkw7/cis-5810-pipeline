"""Re-detect an object every frame by SIFT-matching against one reference taken at Start.
No frame-to-frame state, so nothing drifts and a hand can't drag it away.

mode="table": match on a top-down rectification of the plane at the object's top-face height,
              fit a 2D rigid transform -> x, y, yaw on the table.
mode="6dof":  the Start keypoints are lifted to 3D on that same plane; each frame solvePnPRansac gives
              the full pose (lift, tilt). Falls back to the table fit when too few points agree.

track() returns M, a 4x4 in table centimetres (origin tag centre, X along TL->TR, Y along BL->TL,
Z up), mapping the object at Start to where it is now. splat_pose() turns it into the viewer's 4x4.
"""
import cv2, numpy as np


class KPTracker:
    def __init__(self, K, tag_px, h_cm, mode="table", tag_cm=10.0, ppc=10,
                 extent_cm=(-25, -28, 85, 60), min_inliers=10, min_inliers_6dof=15, smooth=0.5):
        s = tag_cm / 2
        obj = np.float32([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]])   # IPPE_SQUARE order = aruco order
        _, rv, tv = cv2.solvePnP(obj, np.float32(tag_px), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        self.cam = np.eye(4); self.cam[:3, :3] = cv2.Rodrigues(rv)[0]; self.cam[:3, 3] = tv.ravel()  # table -> camera
        R, t = self.cam[:3, :3], self.cam[:3, 3]
        self.H = np.linalg.inv(K @ np.column_stack([R[:, 0], R[:, 1], t + R[:, 2] * h_cm]))  # image px -> plane cm
        x0, y0, w, h = extent_cm
        self.to_canvas = np.array([[ppc, 0, -x0 * ppc], [0, -ppc, (y0 + h) * ppc], [0, 0, 1]], float)
        self.to_cm = np.linalg.inv(self.to_canvas)
        self.size = (w * ppc, h * ppc)
        self.K, self.h, self.mode, self.ppc = K, h_cm, mode, ppc
        self.min_inliers, self.min_inliers_6dof, self.smooth = min_inliers, min_inliers_6dof, smooth
        self.sift = cv2.SIFT_create(4000)
        self.bf = cv2.BFMatcher(cv2.NORM_L2, crossCheck=True)  # mutual NN: the plaid repeats, ratio tests fail
        self.last, self.found_last, self.streak = None, False, 0

    def _rect(self, frame):
        return cv2.warpPerspective(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), self.to_canvas @ self.H, self.size)

    def set_reference(self, frame, box_cm):
        """box_cm = (x0, y0, x1, y1) on the table around the object at Start (e.g. the YOLOE box footprint)."""
        Hc = self.to_canvas @ self.H
        col = cv2.warpPerspective(frame, Hc, self.size)
        p = cv2.perspectiveTransform(np.float32([[box_cm[:2], box_cm[2:]]]), self.to_canvas)[0]
        (x0, y0), (x1, y1) = p.min(0).astype(int), p.max(0).astype(int)
        # GrabCut inside the box so table texture doesn't vote for "didn't move"
        m = np.zeros(col.shape[:2], np.uint8)
        cv2.grabCut(col, m, (x0, y0, x1 - x0, y1 - y0), np.zeros((1, 65)), np.zeros((1, 65)), 5, cv2.GC_INIT_WITH_RECT)
        self.mask = np.isin(m, (1, 3)).astype(np.uint8) * 255
        kp, self.ref_des = self.sift.detectAndCompute(cv2.cvtColor(col, cv2.COLOR_BGR2GRAY), self.mask)
        self.ref_pts = np.float32([k.pt for k in kp])
        ys, xs = np.nonzero(self.mask)
        self.ref_c = np.array([xs.mean(), ys.mean()])
        self.ref_c_cm = (self.to_cm @ [*self.ref_c, 1])[:2]
        if self.mode == "6dof":
            # same object, unrectified view; keypoints lifted onto the top-face plane
            img_mask = cv2.warpPerspective(self.mask, np.linalg.inv(Hc), frame.shape[1::-1], flags=cv2.INTER_NEAREST)
            kp, self.ref_des_img = self.sift.detectAndCompute(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), img_mask)
            xy = cv2.perspectiveTransform(np.float32([[k.pt for k in kp]]), self.H)[0]
            self.ref_img_pts = np.float32([k.pt for k in kp])
            self.ref_3d = np.column_stack([xy, np.full(len(xy), self.h)]).astype(np.float32)
        self.last, self.found_last = np.eye(4), True
        return len(self.ref_pts)

    def track(self, frame):
        """4x4 table-frame motion since Start, or None if the object isn't found (caller holds the last pose)."""
        M, self.used = self._track_table(frame), "table"
        if self.mode == "6dof":
            # A small, nearly flat, soft object has a lift/tilt ambiguity (a hand pressing on it looks like a
            # small tilt). Take the 6DoF pose only when it is clearly off the table, explains clearly more
            # matches than "flat on the table", and has done so for 3 frames in a row.
            M6, n6, n_flat = self._track_6dof(frame, M)
            off_table = M6 is not None and (M6[2, 3] > 5 or _tilt(M6) > 20) and n6 > 2 * n_flat + 10
            self.streak = self.streak + 1 if off_table else 0
            if self.streak >= 3:
                M, self.used = M6, "6dof"
        if M is None:
            self.found_last = False
            return None
        if self.smooth and self.found_last and _close(self.last, M):   # light smoothing, never across a jump
            M = _blend(self.last, M, self.smooth)
        self.last, self.found_last = M, True
        return M

    def _track_table(self, frame):
        kp, des = self.sift.detectAndCompute(self._rect(frame), None)
        if des is None or len(kp) < self.min_inliers:
            return None
        good = self.bf.match(self.ref_des, des)
        if len(good) < self.min_inliers:
            return None
        src = self.ref_pts[[m.queryIdx for m in good]]
        dst = np.float32([kp[m.trainIdx].pt for m in good])
        A, inl = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC,
                                             ransacReprojThreshold=0.4 * self.ppc, maxIters=5000)   # 4 mm
        if A is None:
            return None
        A, n = _rigid(src[inl.ravel() == 1], dst[inl.ravel() == 1], src, dst, 0.4 * self.ppc)
        if n < self.min_inliers:
            return None
        yaw = -np.arctan2(A[1, 0], A[0, 0])                      # canvas y points down
        c = (self.to_cm @ [*(A[:, :2] @ self.ref_c + A[:, 2]), 1])[:2]
        M = np.eye(4)
        M[:2, :2] = [[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]]
        M[:2, 3] = c - M[:2, :2] @ self.ref_c_cm
        return M

    def _track_6dof(self, frame, M_flat):
        """Returns (pose, inliers, inliers the flat pose would have) on the same matches."""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        x0 = y0 = 0
        if self.found_last:   # search near the last pose; the full frame costs ~3x
            p = self._project(self.last).reshape(-1, 2)
            (x0, y0), (x1, y1) = np.maximum(p.min(0) - 200, 0).astype(int), (p.max(0) + 200).astype(int)
            gray = gray[y0:y1, x0:x1]
        kp, des = self.sift.detectAndCompute(gray, None)
        if des is None or len(kp) < self.min_inliers_6dof:
            return None, 0, 0
        good = self.bf.match(self.ref_des_img, des)
        if len(good) < self.min_inliers_6dof:
            return None, 0, 0
        obj = self.ref_3d[[m.queryIdx for m in good]]
        img = np.float32([kp[m.trainIdx].pt for m in good]) + [x0, y0]
        # the reference points lie on one plane: a homography finds the inliers, then IPPE gives the pose.
        # IPPE returns the two mirror solutions a plane allows; keep the one nearer the last pose
        _, inl = cv2.findHomography(self.ref_img_pts[[m.queryIdx for m in good]], img, cv2.RANSAC, 4.0)
        if inl is None or inl.sum() < self.min_inliers_6dof:
            return None, 0, 0
        inl = inl.ravel() == 1
        flat = obj[inl] - [0, 0, self.h]                        # IPPE wants the plane at z = 0
        n, rvs, tvs, errs = cv2.solvePnPGeneric(flat, img[inl], self.K, None, flags=cv2.SOLVEPNP_IPPE)
        up = np.eye(4); up[2, 3] = -self.h
        best = None
        for rv, tv, e in zip(rvs, tvs, np.ravel(errs)):
            T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv.ravel()
            T = T @ up
            M = np.linalg.inv(self.cam) @ T
            if T[:3, 2] @ (T @ [0, 0, self.h, 1])[:3] > 0:   # top face facing away from the camera: can't be it
                continue
            key = (e > 1.5 * np.min(errs), np.linalg.norm(cv2.Rodrigues(self.last[:3, :3].T @ M[:3, :3])[0]))
            if best is None or key < best[0]:
                best = (key, M)
        if best is None:
            return None, 0, 0
        M = best[1]
        if not -2 < M[2, 3] < 40:   # through the table or flying off: a bad PnP
            return None, 0, 0
        count = lambda P: int((np.linalg.norm(self._project(P, obj) - img, axis=1) < 4.0).sum())
        return M, count(M), (count(M_flat) if M_flat is not None else 0)

    def _project(self, M, pts=None):
        T = self.cam @ M
        p, _ = cv2.projectPoints(self.ref_3d if pts is None else pts, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], self.K, None)
        return p.reshape(-1, 2)


def _close(A, B, cm=3.0, deg=15.0):
    d = np.degrees(np.linalg.norm(cv2.Rodrigues(A[:3, :3].T @ B[:3, :3])[0]))
    return np.linalg.norm(A[:3, 3] - B[:3, 3]) < cm and d < deg


def _tilt(M):
    return np.degrees(np.arccos(np.clip(M[2, 2], -1, 1)))


def _rigid(a, b, src, dst, thr):
    """Refit rotation + translation only (the object can't change size), then recount inliers."""
    ma, mb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ma).T @ (b - mb))
    R = (U @ Vt).T
    if np.linalg.det(R) < 0:
        return None, 0
    A = np.column_stack([R, mb - R @ ma])
    return A, int((np.linalg.norm(src @ R.T + A[:, 2] - dst, axis=1) < thr).sum())


def _blend(A, B, a):
    """Move a fraction a of the way from pose A to pose B (rotation along the geodesic)."""
    M = np.eye(4)
    M[:3, :3] = A[:3, :3] @ cv2.Rodrigues(a * cv2.Rodrigues(A[:3, :3].T @ B[:3, :3])[0])[0]
    M[:3, 3] = (1 - a) * A[:3, 3] + a * B[:3, 3]
    return M


def splat_pose(M, ref_xy_cm, rest_pose, corners_splat, meters_per_unit):
    """Table-frame motion M -> 4x4 object pose in the splat frame. ref_xy_cm = tracker.ref_c_cm.
    Uses where the object really was at Start (not the scan position), and assumes its scan heading."""
    C = np.asarray(corners_splat, float); o = C.mean(0)
    ex = C[1] - C[0]; ex /= np.linalg.norm(ex)
    ey = C[0] - C[3]; ey -= ex * (ey @ ex); ey /= np.linalg.norm(ey)
    u = 0.01 / meters_per_unit                                    # splat units per cm
    S = np.eye(4); S[:3, :3] = np.column_stack([ex, ey, np.cross(ex, ey)]) * u; S[:3, 3] = o   # table cm -> splat
    rest = np.asarray(rest_pose, float)
    p = np.linalg.inv(S) @ [*rest[:3, 3], 1]                      # rest centre in table cm
    start = np.eye(4); start[:2, 3] = np.asarray(ref_xy_cm) - p[:2]
    return S @ M @ start @ np.linalg.inv(S) @ rest
