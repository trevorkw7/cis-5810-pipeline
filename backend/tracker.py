import json
from pathlib import Path

import numpy as np

"""for now, default to using an existing local poses.json before we have smth that sends a new poses.json every frame"""

DEFAULT_POSES_JSON = Path(
    r"C:\Users\jason\Desktop\MyThings\College\CIS4810\cis-5810-pipeline"
    r"\pythonviewer\scene\tracking\run_0-90s\poses.json"
)


class Tracker:
    """One per live session. scene: server.current (objects.json entries + camera_calib.json)."""

    def __init__(self, scene, poses_path: Path = DEFAULT_POSES_JSON):
        self.scene = scene
        self.poses_path = Path(poses_path)
        self.poses = {o["id"]: o["rest_pose"] for o in scene["objects"]}

    def _frame0_poses(self) -> dict[str, np.ndarray]:
        if not self.poses_path.exists():
            return {
                obj_id: np.asarray(mat, dtype=np.float64).reshape(4, 4)
                for obj_id, mat in self.poses.items()
            }
        data = json.loads(self.poses_path.read_text())
        frames = data.get("frames") or []
        if not frames or not isinstance(frames[0], dict):
            return {
                obj_id: np.asarray(mat, dtype=np.float64).reshape(4, 4)
                for obj_id, mat in self.poses.items()
            }

        objs = frames[0].get("objects") or {}
        out: dict[str, np.ndarray] = {}
        for obj_id, info in objs.items():
            mat = info.get("pose") if isinstance(info, dict) else info
            if mat is not None:
                arr = np.asarray(mat, dtype=np.float64)
                if arr.size == 16:
                    out[obj_id] = arr.reshape(4, 4)
        return out or {
            obj_id: np.asarray(mat, dtype=np.float64).reshape(4, 4)
            for obj_id, mat in self.poses.items()
        }

    def step(self, jpeg: bytes) -> dict[str, np.ndarray]:
        """JPEG in, {id: 4x4 recentered ply -> splat frame} out."""
        _ = jpeg  # Frame-0 stub: using first frame of poses.json on each step
        latest = self._frame0_poses()
        self.poses = {obj_id: mat.tolist() for obj_id, mat in latest.items()}
        return latest