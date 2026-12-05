# frontend

Vite + React + TS. Train runs the pipeline through the Mac backend (which calls Modal); Live streams the camera and moves the objects.

```
npm install -D concurrently
npm run dev:all
```

Runs on http://localhost:5173 and calls the backend at `API_BASE` in `src/api.ts` (default `http://localhost:8000`). Routes are in [API.md](API.md).
