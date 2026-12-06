"""Clean each object's cut-out by height above the table (runs on a scene folder after training or upload).

The 2D-mask vote leaves two kinds of mistakes: table Gaussians inside the object's mask (seen through a headband,
or its shadow) go with the object, and parts of the object no mask covered stay in the background (a ghost left
behind when it moves). Geometry fixes both: an object stands on the table, so Gaussians at table height belong to
the table, and background Gaussians above the table within the object's footprint, up to its height, belong to it.
"""
import io
import json
import zipfile
from pathlib import Path

import numpy as np
from plyfile import PlyData, PlyElement
from scipy.spatial import cKDTree

from tracker import table_normal

FLOOR = 0.05   # of the object's height: below this it's table (shadow, splat blur at the contact)
REACH = 0.05   # of the object's footprint width: how far outside its upper Gaussians a background one may lie


def xyz(v):
    return np.column_stack([v["x"], v["y"], v["z"]]).astype(float)


def split_by_height(d: Path):
    meta_p = d / "objects" / "objects.json"
    meta = json.loads(meta_p.read_text())
    if meta.get("height_cut") or not meta["objects"]:
        return
    calib = json.loads((d / "live" / "camera_calib.json").read_text())
    cam = np.array(calib["c2w_opencv"])[:3, 3]
    bg = PlyData.read(str(d / "background.ply"))["vertex"].data
    objs = [PlyData.read(str(d / o["ply"]))["vertex"].data for o in meta["objects"]]
    B = xyz(bg)
    centers = np.array([np.median(xyz(v), 0) for v in objs])
    ext = float(np.mean([np.linalg.norm(np.ptp(np.percentile(xyz(v), [2, 98], 0), 0)) for v in objs]))
    n, table = table_normal(B, centers, ext, cam)
    h0 = float(np.median(table @ n))
    u = np.cross(n, [1.0, 0, 0] if abs(n[0]) < 0.9 else [0, 1.0, 0]); u /= np.linalg.norm(u)
    U = np.stack([u, np.cross(n, u)])
    hb, qb = B @ n - h0, B @ U.T
    taken, floor = np.zeros(len(bg), bool), []
    for o, v in zip(meta["objects"], objs):
        X = xyz(v); h = X @ n - h0
        top = np.percentile(h, 98)
        up = h > FLOOR * top
        if top <= 0 or up.sum() < 50:
            continue
        q = X[up] @ U.T
        width = np.linalg.norm(np.ptp(np.percentile(q, [2, 98], 0), 0))
        near = cKDTree(q).query(qb)[0] < REACH * width
        add = near & (hb > FLOOR * top) & (hb < 1.05 * top) & ~taken
        taken |= add
        new = np.concatenate([v[up], bg[add]])
        floor.append(v[~up])                                           # table-height Gaussians go back to the table
        t = np.array(o["rest_pose"])[:3, 3]
        rec = new.copy()
        for k, c in zip("xyz", t):
            rec[k] = rec[k] - c
        PlyData([PlyElement.describe(new, "vertex")]).write(str(d / o["ply"]))
        PlyData([PlyElement.describe(rec, "vertex")]).write(str(d / o["ply_recentered"]))
        o["n_gaussians"] = int(len(new))
        o["height_cut"] = {"to_table": int((~up).sum()), "from_background": int(add.sum())}
    PlyData([PlyElement.describe(np.concatenate([bg[~taken]] + floor), "vertex")]).write(str(d / "background.ply"))
    meta["height_cut"] = True
    meta_p.write_text(json.dumps(meta, indent=2))
    z = d / "scene.zip"                                                # the viewer downloads this: rebuild it
    if z.exists():
        with zipfile.ZipFile(z) as old:
            names = old.namelist()
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as new_z:
            for nm in names:
                if (d / nm).is_file():
                    new_z.write(d / nm, nm)
        z.write_bytes(buf.getvalue())
