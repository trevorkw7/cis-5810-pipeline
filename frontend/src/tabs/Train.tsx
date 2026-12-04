import { useState } from 'react'

const STAGES = ['frames', 'sharpest', 'colmap', 'splatfacto', 'yoloe', 'mobilesam', 'voting', 'dbscan']

export default function Train() {
  const [video, setVideo] = useState<File | null>(null)
  const [prompts, setPrompts] = useState<string[]>(['mug', 'book'])
  const [draft, setDraft] = useState('')

  const add = () => {
    const p = draft.trim()
    if (p && !prompts.includes(p)) setPrompts([...prompts, p])
    setDraft('')
  }

  return (
    <div className="grid">
      <section className="card">
        <h2>Input</h2>
        <label className="field">
          <span>Orbit video</span>
          <input type="file" accept="video/*" onChange={e => setVideo(e.target.files?.[0] ?? null)} />
        </label>
        {video && <p className="muted">{video.name} · {(video.size / 1e6).toFixed(1)} MB</p>}

        <div className="field">
          <span>Object prompts</span>
          <div className="row">
            <input
              value={draft}
              placeholder="e.g. chair"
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

        <button className="primary" disabled={!video || !prompts.length}>Start</button>
      </section>

      <section className="card">
        <h2>Job</h2>
        <p className="muted">No job running</p>
        <progress value={0} max={1} />
        <ol className="stages">
          {STAGES.map(s => <li key={s}>{s}</li>)}
        </ol>
      </section>

      <section className="card">
        <h2>Output</h2>
        <ul className="files">
          <li>background.ply</li>
          {prompts.map((p, i) => <li key={p}>object_{i}.ply <span className="muted">{p}</span></li>)}
        </ul>
      </section>
    </div>
  )
}
