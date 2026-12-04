import { useEffect, useRef, useState } from 'react'
import { mockScenes } from '../api'

export default function Live() {
  const video = useRef<HTMLVideoElement>(null)
  const [devices, setDevices] = useState<MediaDeviceInfo[]>([])
  const [deviceId, setDeviceId] = useState('')
  const [scene, setScene] = useState(mockScenes[0]?.id ?? '')
  const [tracking, setTracking] = useState(false)
  const [error, setError] = useState('')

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

  return (
    <div className="live">
      <div className="toolbar">
        <label>
          Scene
          <select value={scene} onChange={e => setScene(e.target.value)}>
            {mockScenes.map(s => <option key={s.id} value={s.id}>{s.name}</option>)}
          </select>
        </label>
        <label>
          Camera
          <select value={deviceId} onChange={e => setDeviceId(e.target.value)}>
            {devices.map((d, i) => <option key={d.deviceId} value={d.deviceId}>{d.label || `Camera ${i + 1}`}</option>)}
          </select>
        </label>
        <button className="primary" disabled={tracking || !scene} onClick={() => setTracking(true)}>Start tracking</button>
        <button disabled={!tracking} onClick={() => setTracking(false)}>Stop</button>
        <span className={`dot ${tracking ? 'on' : ''}`}>{tracking ? 'tracking' : 'idle'}</span>
      </div>

      <div className="panes">
        <div className="pane">
          <video ref={video} autoPlay playsInline muted />
          {error && <p className="err">{error}</p>}
        </div>
        <div className="pane placeholder">
          <p>3D splat viewer</p>
          <p className="muted">{scene || 'no scene'}</p>
        </div>
      </div>
    </div>
  )
}
