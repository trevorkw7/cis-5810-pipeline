export const API_BASE = 'http://localhost:8000'
export const WS_BASE = API_BASE.replace(/^http/, 'ws')

export type JobStatus = 'queued' | 'running' | 'done' | 'failed'
export type Stage = 'frames' | 'sharpest' | 'colmap' | 'splatfacto' | 'yoloe' | 'mobilesam' | 'voting' | 'dbscan' | 'export'

export interface CreateSceneResponse {
  scene_id: string
  job_id: string
}

export interface Job {
  id: string
  scene_id: string
  status: JobStatus
  stage: Stage | null
  progress: number
  error?: string
}

export interface SceneFile {
  name: string
  url: string
  kind: 'background' | 'object'
  label?: string
}

export interface SceneSummary {
  id: string
  name: string
  status: JobStatus
  created_at: string
}

export interface Scene extends SceneSummary {
  prompts: string[]
  files: SceneFile[]
}

export type Mat4 = number[]

export interface PoseMessage {
  frame: number
  poses: Record<string, Mat4>
}

async function json<T>(res: Response): Promise<T> {
  if (!res.ok) throw new Error(`${res.status} ${res.statusText}`)
  return res.json() as Promise<T>
}

export const api = {
  createScene(video: File, prompts: string[]) {
    const body = new FormData()
    body.append('video', video)
    body.append('prompts', JSON.stringify(prompts))
    return fetch(`${API_BASE}/api/scenes`, { method: 'POST', body }).then(json<CreateSceneResponse>)
  },
  getJob(id: string) {
    return fetch(`${API_BASE}/api/jobs/${id}`).then(json<Job>)
  },
  listScenes() {
    return fetch(`${API_BASE}/api/scenes`).then(json<SceneSummary[]>)
  },
  getScene(id: string) {
    return fetch(`${API_BASE}/api/scenes/${id}`).then(json<Scene>)
  },
  fileUrl(sceneId: string, name: string) {
    return `${API_BASE}/api/scenes/${sceneId}/files/${name}`
  },
  live(sceneId: string, onPoses: (m: PoseMessage) => void) {
    const ws = new WebSocket(`${WS_BASE}/api/scenes/${sceneId}/live`)
    ws.binaryType = 'arraybuffer'
    ws.onmessage = e => onPoses(JSON.parse(e.data))
    return {
      ws,
      send: (jpeg: Blob) => ws.readyState === WebSocket.OPEN && ws.send(jpeg),
      close: () => ws.close(),
    }
  },
}

export const mockScenes: SceneSummary[] = [
  { id: 'demo-desk', name: 'demo-desk', status: 'done', created_at: '2026-12-04T00:00:00Z' },
]
