import JSZip from 'jszip'

export const API_BASE = import.meta.env.VITE_API_BASE ?? 'http://localhost:8000'
export const WS_BASE = API_BASE.replace(/^http/, 'ws')

export const STAGES = ['frames', 'sharpest', 'colmap', 'splatfacto', 'yoloe', 'mobilesam', 'voting', 'dbscan'] as const
export type Stage = 'idle' | (typeof STAGES)[number] | 'done'

export interface TrainStatus {
  stage: Stage
  progress: number
  error: string | null
  objects: string[]
  warnings?: string[]
}

export type Mat4 = number[]

export interface LiveReply {
  frame: number
  poses: Record<string, Mat4>
  fps: number
  run?: string // folder on the server with this run's frames and tracker log
}

export interface SceneObject {
  name: string
  ply: Blob
}

export interface Scene {
  background: Blob
  objects: SceneObject[]
  meta: unknown
  calib: unknown
}

async function ok(res: Response) {
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
  return res
}

export function startTrain(video: File, prompts: string[]) {
  const body = new FormData()
  body.append('video', video)
  body.append('prompts', JSON.stringify(prompts))
  return fetch(`${API_BASE}/api/train`, { method: 'POST', body }).then(ok)
}

export function getTrain(): Promise<TrainStatus> {
  return fetch(`${API_BASE}/api/train`).then(ok).then(r => r.json())
}

export function uploadScene(zip: File) {
  const body = new FormData()
  body.append('scene', zip)
  return fetch(`${API_BASE}/api/scene`, { method: 'POST', body }).then(ok)
}

export function clearScene() {
  return fetch(`${API_BASE}/api/scene`, { method: 'DELETE' }).then(ok)
}

export function fetchScene(): Promise<Blob> {
  // no-store: the file has Last-Modified, so the browser would otherwise reuse an old scene
  return fetch(`${API_BASE}/api/scene.zip`, { cache: 'no-store' }).then(ok).then(r => r.blob())
}

export async function readScene(data: Blob): Promise<Scene> {
  const zip = await JSZip.loadAsync(data)
  const json = async (path: string) => {
    const f = zip.file(path)
    return f ? JSON.parse(await f.async('string')) : null
  }
  const bg = zip.file('background.ply')
  if (!bg) throw new Error('missing background.ply')
  return {
    background: await bg.async('blob'),
    objects: await Promise.all(
      zip.file(/^objects\/[^/]+\.ply$/).map(async f => ({ name: f.name.slice(8, -4), ply: await f.async('blob') })),
    ),
    meta: await json('objects/objects.json'),
    calib: await json('live/camera_calib.json'),
  }
}

export function openLive(onReply: (r: LiveReply) => void, onClose: () => void, refine = true, tracker = 'outline', sixdof = false, hold = 0.5) {
  const ws = new WebSocket(`${WS_BASE}/api/live?refine=${refine ? 1 : 0}&tracker=${tracker}&dof=${sixdof ? 6 : 3}&hold=${hold}`)
  let waiting = false
  ws.onopen = () => ws.send(JSON.stringify({ type: 'start' }))
  ws.onmessage = e => {
    waiting = false
    onReply(JSON.parse(e.data))
  }
  ws.onclose = onClose
  return {
    ready: () => ws.readyState === WebSocket.OPEN && !waiting,
    send(jpeg: Blob) {
      waiting = true
      ws.send(jpeg)
    },
    close: () => ws.close(),
  }
}
