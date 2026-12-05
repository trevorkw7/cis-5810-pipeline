import { useEffect, useRef, useState } from 'react'
import { openLive, readScene, uploadScene, type Scene } from '../api'

export default function Live({ scene, onScene }: { scene: Scene | null; onScene: (s: Scene) => void }) {
  const video = useRef<HTMLVideoElement>(null)
  const live = useRef<ReturnType<typeof openLive> | null>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [deviceId, setDeviceId] = useState('')
  const [tracking, setTracking] = useState(false)
  const [fps, setFps] = useState(0)
  const [error, setError] = useState('')

  // fallback only: Live already shows the last trained scene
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
    if (!deviceId) return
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
  }, [deviceId])

  useEffect(() => {
    if (!tracking) return
    const canvas = document.createElement('canvas')
    const conn = openLive(r => setFps(r.fps), () => setTracking(false))
    live.current = conn
    let raf = 0
    const tick = () => {
      const v = video.current
      if (v && v.videoWidth && conn.ready()) {
        canvas.width = v.videoWidth
        canvas.height = v.videoHeight
        canvas.getContext('2d')!.drawImage(v, 0, 0)
        canvas.toBlob(b => b && conn.send(b), 'image/jpeg', 0.8)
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

  return (
    <div className="live">
      <div className="toolbar">
        <label>
          Camera
          <select value={deviceId} onChange={e => setDeviceId(e.target.value)}>
            {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
          </select>
        </label>
        <button className="primary" disabled={tracking || !scene} onClick={() => setTracking(true)}>Start tracking</button>
        <button disabled={!tracking} onClick={() => setTracking(false)}>Stop</button>
        <span className="muted">
          {scene
            ? `${scene.objects.map(o => o.name).join(', ') || 'no objects'} · ${scene.calib ? 'camera calibrated' : 'no camera_calib.json'}`
            : 'no scene yet: train one first'}
        </span>
        <label className="link">
          load a different scene
          <input type="file" accept=".zip" hidden disabled={tracking} onChange={e => e.target.files?.[0] && loadZip(e.target.files[0])} />
        </label>
        <span className={`dot ${tracking ? 'on' : ''}`}>{tracking ? `${fps.toFixed(1)} fps` : 'idle'}</span>
      </div>

      <div className="panes">
        <div className="pane">
          <video ref={video} autoPlay playsInline muted />
          {error && <p className="err">{error}</p>}
        </div>
        <div className="pane placeholder">
          <p>3D splat viewer</p>
          <p className="muted">{scene ? `background + ${scene.objects.map(o => o.name).join(', ')}` : 'train a scene first'}</p>
        </div>
      </div>
    </div>
  )
}
