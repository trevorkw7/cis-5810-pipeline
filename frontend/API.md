# API

Base: `http://localhost:8000` (`API_BASE` in `src/api.ts`).

| Method | Route | Body | Returns |
|---|---|---|---|
| POST | `/api/train` | multipart: `video`, `prompts` (JSON array) | 200 once started |
| GET | `/api/train` | | `{ stage, progress (0-1), error, objects, warnings }`, polled every 2 s |
| GET | `/api/scene.zip` | | current scene.zip |
| POST | `/api/scene` | multipart: `scene` (scene.zip) | loads a zip instead of training |
| DELETE | `/api/scene` | | clears the current scene (files stay); 409 while training |
| WS | `/api/live` | see below | see below |

`stage`: `idle | frames | sharpest | colmap | splatfacto | yoloe | mobilesam | voting | dbscan | done`

## scene.zip

```
background.ply
objects/<id>.ply              id = <class>_<n>, splat frame
objects/recentered/<id>.ply   centered at the origin
objects/objects.json          per object: id, class, rest_pose
live/camera_calib.json        tripod camera: c2w_opencv, intrinsics, meters_per_unit
```

## WS /api/live

Client sends `{"type": "start"}`, then one JPEG at a time, waiting for each reply:

```
{ "frame": 12, "poses": { "mug_0": [16 floats] }, "fps": 14.2 }
```

A pose is 4x4 row-major: recentered ply → splat frame. At rest it equals `rest_pose`. Replies are also appended to `poses.json` in the scene folder, one per line. No scene loaded: the socket closes with 1011.
