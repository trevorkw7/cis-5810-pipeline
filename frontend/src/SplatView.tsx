import { useEffect, useRef, type RefObject } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'
import { SparkRenderer, SplatMesh, SplatFileType } from '@sparkjsdev/spark'
import type { Mat4, Scene } from './api'

type Calib = { image_size_registered: [number, number]; intrinsics_registered: { fy: number }; c2w_opengl: number[][] }
type Meta = { objects: { id: string; rest_pose: number[][] }[] }

const rowMajor = (m: number[]) => new THREE.Matrix4().set(...(m as Parameters<THREE.Matrix4['set']>))

/** Background + one SplatMesh per object, seen from the calibrated live camera. An object's mesh is its
 *  original (splat-frame) ply, so it is drawn with pose @ inv(rest_pose). */
export default function SplatView({ scene, poses }: { scene: Scene; poses: RefObject<Record<string, Mat4>> }) {
  const box = useRef<HTMLDivElement>(null)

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

    const load = async (blob: Blob) =>
      new SplatMesh({ fileBytes: new Uint8Array(await blob.arrayBuffer()), fileType: SplatFileType.PLY })
    const meshes: Record<string, SplatMesh> = {}
    let dead = false
    load(scene.background).then(m => !dead && three.add(m))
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
      controls.update()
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

  return <div ref={box} className="pane" />
}
