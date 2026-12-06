import { useEffect, useRef, useState } from 'react'
import { API_BASE, clearScene, openLive, readScene, uploadScene, type Mat4, type Scene } from '../api'
import SplatView from '../SplatView'

export default function Live({ scene, onScene }: { scene: Scene | null | undefined; onScene: (s: Scene | null) => void }) {
  const video = useRef<HTMLVideoElement>(null)
  const live = useRef<ReturnType<typeof openLive> | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [deviceId, setDeviceId] = useState('')
  const [clip, setClip] = useState<File | null>(null) // LOCAL TEST: a recorded video instead of the camera
  const [tracking, setTracking] = useState(false)
  const [refine, setRefine] = useState(true) // off: smoothed detections only
  const [kind, setKind] = useState('outline') // which tracker (trials, to compare live)
  const [sixdof, setSixdof] = useState(false) // keypoints: lift and tilt too
  const [hold, setHold] = useState(0.5) // render and compare: below this silhouette overlap, hold the last pose
  const [fps, setFps] = useState(0)
  const [run, setRun] = useState('')
  const [error, setError] = useState('')
  const poses = useRef<Record<string, Mat4>>({})

  const clear = () =>
    clearScene()
      .then(() => onScene(null))
      .catch(e => setError(String(e).includes('409') ? 'Training is running; clear it after it finishes' : String(e)))

  const loadZip = async (file: File) => {
    setError('')
    try {
      const s = await readScene(file)
      await uploadScene(file)
      onScene(s)
    } catch (e) {
      setError(String(e))
    }
  }

  const refreshDevices = async () => {
    const all = await navigator.mediaDevices.enumerateDevices()
    const cams = all.filter(d => d.kind === 'videoinput')
    setDevices(cams)
    return cams
  }

  useEffect(() => {
    navigator.mediaDevices
      .getUserMedia({ video: true })
      .then(s => s.getTracks().forEach(t => t.stop()))
      .then(refreshDevices)
      .then(cams => setDeviceId(cams[0]?.deviceId ?? ''))
      .catch(e => setError(String(e)))
    navigator.mediaDevices.addEventListener('devicechange', refreshDevices)
    return () => navigator.mediaDevices.removeEventListener('devicechange', refreshDevices)
  }, [])

  useEffect(() => {
    if (!clip || !video.current) return
    const url = URL.createObjectURL(clip)
    video.current.srcObject = null
    video.current.src = url
    video.current.loop = true
    return () => URL.revokeObjectURL(url)
  }, [clip])

  useEffect(() => {
    if (!deviceId || clip) return
    let stream: MediaStream | undefined
    navigator.mediaDevices
      .getUserMedia({ video: { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } } })
      .then(s => {
        stream = s
        if (video.current) video.current.srcObject = s
        setError('')
      })
      .catch(e => setError(String(e)))
    return () => stream?.getTracks().forEach(t => t.stop())
  }, [deviceId, clip])

  useEffect(() => {
    if (!tracking) return
    const canvas = document.createElement('canvas')
    const conn = openLive(
      r => {
        poses.current = r.poses
        setFps(r.fps)
        setRun(r.run ?? '')
      },
      () => setTracking(false),
      refine,
      kind,
      sixdof,
      hold,
    )
    live.current = conn
    let raf = 0
    let encoding = false // toBlob is async: don't queue a second frame before the first is sent
    const tick = () => {
      const v = video.current
      if (v && v.videoWidth && conn.ready() && !encoding) {
        encoding = true
        canvas.width = v.videoWidth
        canvas.height = v.videoHeight
        canvas.getContext('2d')!.drawImage(v, 0, 0)
        canvas.toBlob(b => {
          encoding = false
          if (b && conn.ready()) conn.send(b)
        }, 'image/jpeg', 0.8)
      }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(raf)
      conn.close()
      live.current = null
    }
  }, [tracking])

  const classes = Object.entries(
    (scene?.objects ?? []).reduce<Record<string, string[]>>((acc, o) => {
      const cls = o.name.replace(/_\d+$/, '')
      ;(acc[cls] ??= []).push(o.name)
      return acc
    }, {}),
  )

  return (
    <div className="live">
      <div className="toolbar">
        <label>
          Camera
          <select value={deviceId} onChange={e => setDeviceId(e.target.value)}>
            {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
          </select>
        </label>
        <label>
          or video
          <input type="file" accept="video/*" disabled={tracking} onChange={e => setClip(e.target.files?.[0] ?? null)} />
        </label>
        <label>
          Tracker
          <select value={kind} disabled={tracking} onChange={e => setKind(e.target.value)}>
            <option value="outline">Outline fit</option>
            <option value="mask">Mask footprint</option>
            <option value="keypoint">Keypoints</option>
            <option value="render">Render and compare</option>
          </select>
        </label>
        <label>
          <input type="checkbox" checked={refine} disabled={tracking} onChange={e => setRefine(e.target.checked)} />
          Splat refine
        </label>
        {kind === 'keypoint' && (
          <label>
            <input type="checkbox" checked={sixdof} disabled={tracking} onChange={e => setSixdof(e.target.checked)} />
            6DoF
          </label>
        )}
        {kind === 'render' && (
          <label title="Below this overlap between the splat's silhouette and the detector's mask, the twin holds its last pose">
            Min overlap {hold.toFixed(2)}
            <input type="range" min={0.1} max={0.8} step={0.05} value={hold} disabled={tracking} onChange={e => setHold(+e.target.value)} />
          </label>
        )}
        <button className="primary" disabled={tracking || !scene} onClick={() => setTracking(true)}>Start tracking</button>
        <button disabled={!tracking} onClick={() => setTracking(false)}>Stop</button>
        <span className={`dot ${tracking ? 'on' : ''}`}>{tracking ? `${fps.toFixed(1)} fps` : 'idle'}</span>
        {run && !tracking && (
          <a href={`${API_BASE}/api/runs/${run.split('/').pop()}.zip`} title="frames.mp4, frames.jsonl (tracker decisions per frame), meta.json">Download run</a>
        )}
      </div>

      <div className="panes">
        <div className="pane">
          <video ref={video} autoPlay playsInline muted />
          {error && <p className="err">{error}</p>}
        </div>
        {scene ? (
          <SplatView scene={scene} poses={poses} />
        ) : (
          <div className="pane placeholder">
            <p>3D splat viewer</p>
          </div>
        )}
      </div>

      <div className="grid">
        <section className="card">
          <div className="head">
            <h2>Scene</h2>
            {scene && <button disabled={tracking} onClick={clear}>Clear</button>}
          </div>
          {scene ? (
            <>
              <table className="classes">
                <tbody>
                  {classes.map(([cls, names]) => (
                    <tr key={cls}>
                      <td>{cls}</td>
                      <td>
                        <div className="chips">
                          {names.map(n => <span key={n} className="chip plain">{n}</span>)}
                        </div>
                      </td>
                    </tr>
                  ))}
                </tbody>
              </table>
              {!classes.length && <p className="muted">No objects</p>}
              <p className={scene.calib ? 'ok' : 'err'}>
                {scene.calib ? 'Camera calibrated' : 'No live/camera_calib.json, tracking needs it'}
              </p>
            </>
          ) : (
            <p className="muted">{scene === undefined ? 'Loading scene…' : 'No scene. Train one or load a zip.'}</p>
          )}
        </section>

        <section className="card">
          <h2>Load scene</h2>
          <label className="field">
            <span>scene.zip</span>
            <input type="file" accept=".zip" disabled={tracking} onChange={e => e.target.files?.[0] && loadZip(e.target.files[0])} />
          </label>
          <p className="muted">Must contain:</p>
          <ul className="files muted">
            <li>background.ply</li>
            <li>objects/&lt;class&gt;_&lt;n&gt;.ply</li>
            <li>objects/recentered/&lt;class&gt;_&lt;n&gt;.ply</li>
            <li>objects/objects.json</li>
            <li>live/camera_calib.json</li>
          </ul>
        </section>
      </div>
    </div>
  )
}
