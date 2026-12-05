# API

Base: `http://localhost:8000` (`API_BASE` in `src/api.ts`). The backend runs on the Mac and calls Modal for training. CORS must allow `http://localhost:5173`.

| Method | Route | Body | Returns |
|---|---|---|---|
| POST | `/api/train` | multipart: `video` (file), `prompts` (JSON string array) | 200 once started |
| GET | `/api/train` | | `{ stage, progress, error, objects, warnings }` |
| GET | `/api/scene.zip` | | current scene.zip |
| POST | `/api/scene` | multipart: `scene` (scene.zip) | 200 once unzipped; optional fallback |
| WS | `/api/live` | see below | see below |

## Train status

The frontend polls `GET /api/train` every 2 s.

- `stage`: `idle | frames | sharpest | colmap | splatfacto | yoloe | mobilesam | voting | dbscan | done`
- `progress`: 0 to 1 overall
- `error`: string or null
- `objects`: object names, filled when done
- `warnings`: strings, e.g. a prompt that produced no object, or no still ending for camera calibration

When `stage` is `done`, the backend holds the scene and the frontend fetches `/api/scene.zip`. Both tabs load the last trained scene on open, so nothing needs uploading. `POST /api/scene` is only a fallback to load a different scene.zip.

## scene.zip

```
background.ply
objects/<name>_<n>.ply
objects/recentered/*.ply
objects/objects.json
live/camera_calib.json
```

The browser unzips it to render the splats.

## WS /api/live

1. Client sends `{"type": "start"}`.
2. Client sends one binary JPEG frame and waits for the reply before sending the next.
3. Server replies per frame:

```
{ "frame": 12, "poses": { "mug_0": [16 floats] }, "fps": 14.2 }
```

Poses are 4x4, row-major, in the scene frame. The backend also appends each reply to `poses.json` in the scene folder.
