class Tracker:
    """One per live session. scene: server.current (objects.json entries + camera_calib.json)."""

    def __init__(self, scene):
        self.scene = scene
        self.poses = {o["id"]: o["rest_pose"] for o in scene["objects"]}
        # TODO(live): one-time setup from track_object_poses.py (object points, initial masks)

    def step(self, jpeg: bytes) -> dict:
        """JPEG in, {id: 4x4 recentered ply -> splat frame} out. Stub: rest poses, nothing moves.

        TODO(live): lift the tracker that already works offline, don't rewrite it:
          track_object_poses.py and notebooks/track_objects_and_view.ipynb ("4. Tracker definitions",
          track_one_pnp), run one frame at a time instead of over a video window.
        They output delta_from_rest (original ply); return delta_from_rest @ rest_pose here.
        Camera: calib["c2w_opencv"]; calib["intrinsics_registered"] is for image_size_registered,
        so scale fx, fy, cx, cy by frame width / registered width.
        """
        return self.poses
