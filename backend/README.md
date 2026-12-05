# backend

Mac server for the web app (`frontend/API.md`). Training runs on Modal; live tracking will run here.

```
cd backend && python3 -m venv .venv && .venv/bin/pip install modal fastapi "uvicorn[standard]" python-multipart
.venv/bin/modal setup                      # once, stores the token in ~/.modal.toml
.venv/bin/modal deploy modal_app.py        # after changing modal_app.py or pipeline/
.venv/bin/uvicorn server:app --host 127.0.0.1 --port 8000
```

- `modal_app.py`: `train(video, prompts, steps)` on an L4. Stages (cached per scene on the `cis5810-scenes` volume):
  still ending → 60 sharpest frames → COLMAP (ns-process-data) → splatfacto → live camera registration →
  YOLOE → MobileSAM mask voting. Returns `scene.zip`. CLI: `modal run modal_app.py --video X.MOV --prompts '["white mug"]'`
  writes `~/scenes/<scene>.zip`.
- `pipeline/`: `detect_prompts.py`, `splat_mask_voting.py`, `register_camera.py` (run inside Modal).
- `server.py`: `POST/GET /api/train`, `GET /api/scene.zip`, `POST /api/scene`, `WS /api/live` (stub, TODOs).
  Scenes are kept in `~/scenes/<name>/`; the last one loads on startup.

Filming: orbit the table, then set the phone on the tripod (the live camera spot) and hold still 3–5 s with
the AprilTag in view. That still ending gives `live/camera_calib.json` and the metric scale; without one, the last 0.6 s of the video is used (with a warning).

IMG_5571 (7k steps, half res, L4; an H100 trained in 129 s vs 132–193 s, not worth ~5x the price): frames 11–16 s, COLMAP 3–4.5 min (CPU), train 2.2–3.2 min, export 22–37 s,
YOLOE 8–13 s, voting 13–19 s; about 7–10 min and $0.20–0.25 per scan.
