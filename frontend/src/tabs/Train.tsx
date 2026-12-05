import { useEffect, useState } from 'react'
import { API_BASE, STAGES, clearScene, fetchScene, getTrain, readScene, startTrain, type Scene, type TrainStatus } from '../api'

const mb = (b: Blob) => `${(b.size / 1e6).toFixed(1)} MB`

export default function Train({ scene, onScene }: { scene: Scene | null | undefined; onScene: (s: Scene | null) => void }) {
  const [video, setVideo] = useState<File | null>(null)
  const [prompts, setPrompts] = useState<string[]>([])
  const [draft, setDraft] = useState('')
  const [status, setStatus] = useState<TrainStatus | null>(null)
  const [polling, setPolling] = useState(false)
  const [error, setError] = useState('')

  const add = () => {
    const p = draft.trim()
    if (p && !prompts.includes(p)) setPrompts([...prompts, p])
    setDraft('')
  }

  const start = async () => {
    if (!video) return
    setError('')
    try {
      await startTrain(video, prompts)
      setPolling(true)
    } catch (e) {
      setError(String(e))
    }
  }

  const clear = async () => {
    setError('')
    try {
      await clearScene()
      onScene(null)
      setStatus(null)
    } catch (e) {
      setError(String(e))
    }
  }

  // pick up a job that was started before this page opened
  useEffect(() => {
    getTrain()
      .then(s => {
        setStatus(s)
        if (s.stage !== 'idle' && s.stage !== 'done' && !s.error) setPolling(true)
      })
      .catch(() => {})
  }, [])

  useEffect(() => {
    if (!polling) return
    const id = setInterval(async () => {
      try {
        const s = await getTrain()
        setStatus(s)
        if (s.error) {
          setError(s.error)
          setPolling(false)
        } else if (s.stage === 'done') {
          setPolling(false)
          onScene(await readScene(await fetchScene()))
        }
      } catch (e) {
        setError(String(e))
        setPolling(false)
      }
    }, 2000)
    return () => clearInterval(id)
  }, [polling, onScene])

  const current = status ? STAGES.indexOf(status.stage as (typeof STAGES)[number]) : -1
  const done = status?.stage === 'done'

  return (
    <div className="grid">
      <section className="card">
        <h2>Input</h2>
        <label className="field">
          <span>Orbit video</span>
          <input type="file" accept="video/*" onChange={e => setVideo(e.target.files?.[0] ?? null)} />
        </label>

        <div className="field">
          <span>Object prompts</span>
          <div className="row">
            <input
              value={draft}
              placeholder="e.g. mug"
              onChange={e => setDraft(e.target.value)}
              onKeyDown={e => e.key === 'Enter' && add()}
            />
            <button onClick={add}>Add</button>
          </div>
          <div className="chips">
            {prompts.map(p => (
              <span key={p} className="chip">
                {p}
                <button onClick={() => setPrompts(prompts.filter(x => x !== p))}>×</button>
              </span>
            ))}
          </div>
        </div>

        <button className="primary" disabled={!video || !prompts.length || polling} onClick={start}>
          {polling ? 'Training…' : 'Start'}
        </button>
      </section>

      <section className="card">
        <h2>Job</h2>
        <progress value={status?.progress ?? 0} max={1} />
        <ol className="stages">
          {STAGES.map((s, i) => (
            <li key={s} className={done || i < current ? 'past' : i === current ? 'now' : ''}>{s}</li>
          ))}
        </ol>
        {error && <p className="err">{error}</p>}
        {!!status?.warnings?.length && (
          <ul className="warnings">{status.warnings.map(w => <li key={w}>{w}</li>)}</ul>
        )}
      </section>

      <section className="card">
        <div className="head">
          <h2>Objects</h2>
          {polling ? <span className="muted">training…</span> : scene && <button onClick={clear}>Clear</button>}
        </div>
        {scene ? (
          <ul className="files">
            <li>background.ply <span className="muted">{mb(scene.background)}</span></li>
            {scene.objects.map(o => (
              <li key={o.name}>{o.name} <span className="muted">{mb(o.ply)}</span></li>
            ))}
            <li>
              <a href={`${API_BASE}/api/scene.zip`} download="scene.zip">Download scene.zip</a>
              <span className="muted"> {scene.calib ? 'with camera calibration' : 'no camera calibration'}</span>
            </li>
          </ul>
        ) : (
          <p className="muted">{scene === undefined ? 'Loading scene…' : 'No scene yet'}</p>
        )}
      </section>
    </div>
  )
}
