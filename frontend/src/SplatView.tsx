import { useEffect, useRef, useState, type RefObject } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { SparkRenderer, SplatMesh, SplatFileType } from '@sparkjsdev/spark'
import type { Mat4, Scene } from './api'

type Calib = {
  image_size_registered: [number, number]
  intrinsics_registered: { fy: number }
  c2w_opengl: number[][]
}
type Meta = { objects: { id: string; rest_pose: number[][] }[] }

const rowMajor = (m: number[]) => new THREE.Matrix4().set(...(m as Parameters<THREE.Matrix4['set']>))

/** Background + one SplatMesh per object, seen from the calibrated live camera. An object's mesh is its
 *  original (splat-frame) ply, so it is drawn with pose @ inv(rest_pose). */
export default function SplatView({ scene, poses }: { scene: Scene; poses: RefObject<Record<string, Mat4>> }) {
  const box = useRef<HTMLDivElement>(null)
  const ctl = useRef<OrbitControls | null>(null)
  const [orbit, setOrbit] = useState('') // '' off, 'view': the first view's centre, else an object id to circle
  const orbitRef = useRef(orbit)
  orbitRef.current = orbit

  useEffect(() => {
    const el = box.current!
    const calib = scene.calib as Calib | null
    const meta = scene.meta as Meta
    const renderer = new THREE.WebGLRenderer({ antialias: false })
    renderer.setPixelRatio(window.devicePixelRatio)
    el.appendChild(renderer.domElement)
    const three = new THREE.Scene()
    three.add(new SparkRenderer({ renderer }))

    const [W, H] = calib?.image_size_registered ?? [16, 9]
    const fy = calib?.intrinsics_registered.fy ?? H
    const camera = new THREE.PerspectiveCamera((2 * Math.atan(H / 2 / fy) * 180) / Math.PI, W / H, 0.01, 100)
    if (calib) {
      const c2w = rowMajor(calib.c2w_opengl.flat())
      c2w.decompose(camera.position, camera.quaternion, camera.scale)
      camera.up.set(0, 1, 0).applyQuaternion(camera.quaternion)
    }
    const rest: Record<string, THREE.Matrix4> = {}
    const center = new THREE.Vector3()
    for (const o of meta?.objects ?? []) {
      rest[o.id] = rowMajor(o.rest_pose.flat())
      center.add(new THREE.Vector3().setFromMatrixPosition(rest[o.id]).divideScalar(meta.objects.length))
    }
    // orbit around the point on the view axis level with the objects, so the first view is exactly the camera's
    const dist = meta?.objects?.length ? camera.position.distanceTo(center) : 1
    const target = camera.position.clone().add(new THREE.Vector3(0, 0, -dist).applyQuaternion(camera.quaternion))
    const controls = new OrbitControls(camera, renderer.domElement) // its constructor already calls update()
    controls.target.copy(target)
    controls.update()
    controls.saveState() // Reset view goes back here
    // orbit about the table's normal, so the camera keeps its height above the table. Until the plane is fit: camera up
    const up = camera.up.clone()
    let floor: THREE.Vector3 | null = null
    ctl.current = controls

    const load = async (blob: Blob) =>
      new SplatMesh({ fileBytes: new Uint8Array(await blob.arrayBuffer()), fileType: SplatFileType.PLY })
    const meshes: Record<string, SplatMesh> = {}
    let dead = false
    load(scene.background).then(async m => {
      if (dead) return
      three.add(m)
      await m.initialized
      const plane = tablePlane(m, center, dist, camera.position)
      if (plane) {
        up.copy(plane[0])
        floor = plane[1]
      }
    })
    for (const o of scene.objects)
      load(o.ply).then(m => {
        if (dead) return
        meshes[o.name] = m
        three.add(m)
      })

    const resize = () => {
      renderer.setSize(el.clientWidth, el.clientHeight)
      camera.aspect = el.clientWidth / el.clientHeight
      camera.updateProjectionMatrix()
    }
    const ro = new ResizeObserver(resize)
    ro.observe(el)
    resize()

    renderer.setAnimationLoop(() => {
      for (const [id, m] of Object.entries(meshes)) {
        const p = poses.current?.[id]
        const r = rest[id]
        const M = p && r ? rowMajor(p).multiply(r.clone().invert()) : new THREE.Matrix4()
        M.decompose(m.position, m.quaternion, m.scale)
      }
      const o = orbitRef.current
      const p = o && o !== 'view' ? poses.current?.[o] : undefined
      if (p) controls.target.set(p[3], p[7], p[11]) // circle the object where it is now
      else if (o && rest[o]) controls.target.setFromMatrixPosition(rest[o]) // not tracking: where it was scanned
      if (o) camera.position.sub(controls.target).applyAxisAngle(up, 0.005).add(controls.target)
      controls.update()
      const below = floor ? camera.position.clone().sub(floor).dot(up) : 1
      if (below < 0) camera.position.addScaledVector(up, -below) // never under the table (dragging included)
      renderer.render(three, camera)
    })

    return () => {
      dead = true
      ro.disconnect()
      renderer.setAnimationLoop(null)
      controls.dispose()
      three.traverse(o => (o as Partial<SplatMesh>).dispose?.())
      renderer.dispose()
      el.removeChild(renderer.domElement)
    }
  }, [scene, poses])

  const ids = ((scene.meta as Meta)?.objects ?? []).map(o => o.id)
  return (
    <div ref={box} className="pane" style={{ position: 'relative' }}>
      <div style={{ position: 'absolute', top: 8, left: 8, zIndex: 1, display: 'flex', gap: 6 }}>
        <button onClick={() => { setOrbit(''); ctl.current?.reset() }}>Reset view</button>
        <select value={orbit} onChange={e => { if (e.target.value === 'view') ctl.current?.reset(); setOrbit(e.target.value) }}>
          <option value="">No orbit</option>
          <option value="view">Orbit view centre</option>
          {ids.map(id => <option key={id} value={id}>Orbit {id}</option>)}
        </select>
      </div>
    </div>
  )
}

/** The table: the plane through the most background Gaussians near the objects (RANSAC), with every object centre on
 * the camera's side of it. Returns [normal toward the camera, a point on it]. Tolerance and reach scale with the
 * camera's distance to the objects, so no scene-specific numbers. */
function tablePlane(m: SplatMesh, center: THREE.Vector3, dist: number, cam: THREE.Vector3) {
  const pts: THREE.Vector3[] = []
  m.forEachSplat((_i, c) => {
    if (c.distanceTo(center) < dist) pts.push(c.clone())
  })
  if (pts.length < 100) return null
  const sample = Array.from({ length: Math.min(pts.length, 20000) }, () => pts[(Math.random() * pts.length) | 0])
  const thr = 0.01 * dist
  const pick = () => sample[(Math.random() * sample.length) | 0]
  let best: [THREE.Vector3, THREE.Vector3] | null = null
  let bestN = 0
  for (let k = 0; k < 300; k++) {
    const a = pick()
    const n = new THREE.Vector3().crossVectors(pick().clone().sub(a), pick().clone().sub(a))
    if (n.lengthSq() < 1e-12) continue
    n.normalize()
    if (n.dot(cam.clone().sub(a)) < 0) n.negate()
    if (n.dot(center.clone().sub(a)) <= 0) continue // the objects stand on it, on the camera's side
    const d = n.dot(a)
    let cnt = 0
    for (const p of sample) if (Math.abs(n.dot(p) - d) < thr) cnt++
    if (cnt > bestN) [best, bestN] = [[n, a], cnt]
  }
  return best
}
