"""Keypoint tracker (kp_tracker.py) behind the live interface: step(jpeg) -> {id: 4x4}.

First frame: the AprilTag gives the stream's focal length and the table plane (as in mask_tracker), YOLOE boxes each
object, and that view becomes the object's keypoint reference. Later frames: SIFT match to it -> x, y, yaw on the table.
Assumes each object has its scan heading at Start. A match that puts it outside the detector's box is ignored; then
the box gives position and the last heading is kept.
"""
import numpy as np

from kp_tracker import KPTracker, splat_pose
from mask_tracker import MaskTracker, TAG
from tracker import Detector

import cv2


class KPLive:
    refine = None

    def __init__(self, scene, mode="table"):
        self.mode = mode                                               # "6dof": lift and tilt too (see kp_tracker)
        self.cal = cal = scene["calib"]
        self.mpu = cal["meters_per_unit"]
        self.P_tag = np.array(cal["tag"]["corners_splat"])
        self.tag_cm = 100 * cal["tag"]["size_m"]
        o = self.P_tag.mean(0)
        n = np.cross(self.P_tag[1] - self.P_tag[0], self.P_tag[3] - self.P_tag[0]); n /= np.linalg.norm(n)
        if (np.array(cal["c2w_opencv"])[:3, 3] - o) @ n < 0:
            n = -n
        self.objs = []
        for ob in scene["objects"]:
            rest = np.array(ob["rest_pose"], float)
            from plyfile import PlyData
            v = PlyData.read(str(scene["dir"] / ob["ply_recentered"]))["vertex"].data
            W = np.column_stack([v[k] for k in "xyz"]).astype(float) @ rest[:3, :3].T + rest[:3, 3]
            top_cm = float(np.percentile((W - o) @ n, 95)) * self.mpu * 100     # the top face: what SIFT sees
            self.objs.append(dict(id=ob["id"], cls=ob.get("class", ob["id"].rsplit("_", 1)[0]), rest=rest,
                                  h=top_cm, kp=None, pose=rest))
        self.detect = Detector.get([ob["cls"] for ob in self.objs])
        self.K = None

    def _foot(self, ob, box):
        """bottom centre of a detection box -> table cm"""
        return cv2.perspectiveTransform(np.float32([[[(box[0] + box[2]) / 2, box[3]]]]), ob["H0"])[0, 0]

    def step(self, jpeg):
        bgr = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
        if bgr is not None and self.K is None and MaskTracker._camera(self, bgr):
            c, ids, _ = TAG.detectMarkers(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY))
            tag = c[list(ids.ravel()).index(0)][0]
            boxes, _ = self.detect(bgr)
            for ob in self.objs:
                b = boxes.get(ob["cls"])
                if not b:
                    continue
                kp = ob["kp"] = KPTracker(self.K, tag, ob["h"], self.mode, self.tag_cm)
                R, t = kp.cam[:3, :3], kp.cam[:3, 3]
                ob["H0"] = np.linalg.inv(self.K @ np.column_stack([R[:, 0], R[:, 1], t]))   # image -> the table, cm
                x0, y0, x1, y1 = b[0][:4]
                q = cv2.perspectiveTransform(np.float32([[[x0, y0], [x1, y0], [x1, y1], [x0, y1]]]), kp.H)[0]
                kp.set_reference(bgr, (*q.min(0), *q.max(0)))
                ob["M"], ob["foot0"], ob["r"] = np.eye(4), self._foot(ob, b[0]), 0.5 * float(np.linalg.norm(np.ptp(q, 0)))
        elif bgr is not None and self.K is not None:
            boxes, _ = self.detect(bgr)
            for ob in self.objs:
                kp = ob["kp"]
                if not kp:
                    continue
                M = kp.track(bgr)
                b = boxes.get(ob["cls"])
                # where the detector's box says it is: its bottom edge stands on the table, moved as much as since Start
                c = kp.ref_c_cm + self._foot(ob, b[0]) - ob["foot0"] if b else None
                # leftover table features in the reference can "match" the empty spot where it started: a match must
                # agree with the box to within half the object's size. Without one, the box gives position, turn held.
                if M is not None and (c is None or np.linalg.norm(M[:2, :2] @ kp.ref_c_cm + M[:2, 3] - c) < ob["r"]):
                    ob["M"] = M
                elif c is not None:
                    ob["M"] = ob["M"].copy()
                    ob["M"][:2, 3] = c - ob["M"][:2, :2] @ kp.ref_c_cm
                ob["pose"] = splat_pose(ob["M"], kp.ref_c_cm, ob["rest"], self.P_tag, self.mpu)
        return {ob["id"]: np.asarray(ob["pose"]).tolist() for ob in self.objs}
