# API

Base: `http://localhost:8000` (`API_BASE` in `src/api.ts`). Types live in the same file.

| Method | Route | Body | Returns |
|---|---|---|---|
| POST | `/api/scenes` | multipart: `video` (file), `prompts` (JSON string array) | `{ scene_id, job_id }` |
| GET | `/api/jobs/{job_id}` | | `{ id, scene_id, status, stage, progress, error? }` |
| GET | `/api/scenes` | | `[{ id, name, status, created_at }]` |
| GET | `/api/scenes/{scene_id}` | | scene summary + `prompts`, `files: [{ name, url, kind, label? }]` |
| GET | `/api/scenes/{scene_id}/files/{name}` | | `.ply` bytes (`background.ply`, `object_0.ply`, ...) |
| WS | `/api/scenes/{scene_id}/live` | client sends binary JPEG frames | per frame: `{ frame, poses: { "<object_id>": Mat4 } }` |

`status`: `queued | running | done | failed`

`stage`: `frames | sharpest | colmap | splatfacto | yoloe | mobilesam | voting | dbscan | export`

`progress`: 0 to 1, for the current job overall.

`Mat4`: 16 numbers, row-major, object pose in the scene (world) frame. `object_id` matches `object_{i}` in the file names.

CORS must allow `http://localhost:5173`.
