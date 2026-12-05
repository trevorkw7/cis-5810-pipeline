"""Scan-to-splat on Modal: one phone video + text prompts -> splat -> background.ply + per-object plys.

Port of notebooks scan_to_splat.ipynb. Stages, each cached on the Modal Volume under /vol/scenes/<scene>/:
  frames  video -> NUM_FRAMES sharpest frames                (ffmpeg + Laplacian variance)
  colmap  ns-process-data images (COLMAP, sequential)        -> proc/
  train   ns-train splatfacto + ns-export gaussian-splat     -> splat/s<steps>_d<downscale>/splat.ply
  detect  YOLOE open-vocabulary boxes per prompt             -> det/<hash>/detections.json
  vote    MobileSAM masks voted onto the splat + DBSCAN      -> result/<hash>/
From the Mac backend:
  train = modal.Function.from_name("cis5810-scan", "train")
  call = train.spawn(video_bytes, {"mug": "white mug"}, 7000, "demo")   # returns at once
  modal.Dict.from_name("cis5810-progress").get(call.object_id)     # {stage, stage_index, pct, msg, ...}
  r = call.get()                                                   # r["zip"] = scene.zip bytes, r["warnings"]
A stage reruns only when its inputs change (or rerun_from names it or an earlier stage).

  modal deploy modal_app.py
  modal run modal_app.py --video ~/IMG_5571.MOV --prompts '{"mug":"white mug"}' --scene img5571
      -> ~/scenes/img5571.zip (background.ply, objects/, live/camera_calib.json) for the web app's Live tab
"""
import hashlib
import json
import os
import time

import modal

APP = "cis5810-scan"
VOL = "/vol"
WEIGHTS = "/root/weights"
PIPE = "/root/pipeline"
STAGES = ["frames", "colmap", "train", "calib", "detect", "vote"]

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("git", "ffmpeg", "colmap", "wget", "libgl1", "libglib2.0-0", "build-essential", "g++", "clang", "cmake", "ninja-build")
    .env({
        "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD": "1",
        "QT_QPA_PLATFORM": "offscreen",
        "TORCH_CUDA_ARCH_LIST": "8.0;8.6;8.9",  # A100, A10, L4
        "CUDA_HOME": "/usr/local/cuda", "CC": "gcc", "CXX": "g++",
    })
    .pip_install("torch==2.4.1", "torchvision==0.19.1", index_url="https://download.pytorch.org/whl/cu121")
    .pip_install("numpy<2", "nerfstudio==1.1.5", "ultralytics>=8.3.150", "opencv-python==4.10.0.84",
                 "opencv-python-headless==4.10.0.84", "scikit-learn", "plyfile")
    # gsplat compiled ahead of time (the PyPI wheel JIT-compiles on first use, ~10 min per container)
    .run_commands("MAX_JOBS=8 pip install --no-build-isolation --no-deps --force-reinstall "
                  "git+https://github.com/nerfstudio-project/gsplat.git@v1.4.0")
    .run_commands(
        f"mkdir -p {WEIGHTS} && cd {WEIGHTS} && "
        "wget -q https://github.com/ultralytics/assets/releases/download/v8.4.0/mobile_sam.pt && "
        "python -c \"from ultralytics import YOLOE; m = YOLOE('yoloe-11s-seg.pt'); "
        "t = ['white mug']; m.set_classes(t, m.get_text_pe(t))\"")
    .pip_install("pycolmap", "numpy<2")  # live camera registration reads the COLMAP model
    # COLMAP with CUDA (same tool as the Colab's apt colmap, but SIFT extraction/matching run on the GPU).
    # Installed to /usr/local/bin, ahead of the apt build on PATH; the apt one stays as a fallback.
    .apt_install("libboost-program-options-dev", "libboost-filesystem-dev", "libboost-graph-dev",
                 "libboost-system-dev", "libeigen3-dev", "libflann-dev", "libfreeimage-dev", "libmetis-dev",
                 "libgoogle-glog-dev", "libgtest-dev", "libsqlite3-dev", "libglew-dev", "qtbase5-dev",
                 "libqt5opengl5-dev", "libcgal-dev", "libceres-dev")
    .run_commands(
        "git clone --depth 1 --branch 3.9.1 https://github.com/colmap/colmap.git /opt/colmap-src && "
        "cmake -S /opt/colmap-src -B /opt/colmap-src/build -GNinja -DCMAKE_BUILD_TYPE=Release "
        "-DCUDA_ENABLED=ON -DCMAKE_CUDA_ARCHITECTURES='80;86;89;90' -DGUI_ENABLED=OFF && "
        "ninja -C /opt/colmap-src/build -j8 && ninja -C /opt/colmap-src/build install && "
        "rm -rf /opt/colmap-src && colmap -h | head -3")
    .add_local_dir(os.path.join(os.path.dirname(__file__), "pipeline"), PIPE)
)

app = modal.App(APP, image=image)
vol = modal.Volume.from_name("cis5810-scenes", create_if_missing=True)
progress = modal.Dict.from_name("cis5810-progress", create_if_missing=True)


def _progress(stage, pct=0.0, msg="", **kw):
    """progress[<function call id>] = {stage, stage_index, n_stages, pct (0-100 within stage), msg, t}."""
    cid = modal.current_function_call_id()
    st = {"stage": stage, "stage_index": STAGES.index(stage) if stage in STAGES else len(STAGES),
          "n_stages": len(STAGES), "pct": round(pct, 1), "msg": msg, "t": time.time(), **kw}
    if cid:
        try:
            progress[cid] = st
        except Exception as e:  # never fail the job over progress
            print("progress write failed:", e)


def _h(*parts):
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:10]


def _norm_prompts(prompts):
    """{"mug": "white mug"} or ["white mug", ...] -> {"white_mug": "white mug"}."""
    import re
    if isinstance(prompts, str):
        prompts = json.loads(prompts)
    if isinstance(prompts, (list, tuple)):
        prompts = {re.sub(r"\W+", "_", p.strip().lower()).strip("_"): p for p in prompts}
    return dict(prompts)


def _sh(cmd, log=None, cwd=None):
    import subprocess
    print("$", cmd if isinstance(cmd, str) else " ".join(cmd), flush=True)
    with open(log, "w") if log else open(os.devnull, "w") as f:
        r = subprocess.run(cmd, shell=isinstance(cmd, str), cwd=cwd,
                           stdout=f if log else None, stderr=subprocess.STDOUT if log else None)
    if r.returncode:
        tail = open(log).read()[-3000:] if log else ""
        raise RuntimeError(f"command failed ({r.returncode}): {cmd}\n{tail}")


class Stage:
    def __init__(self, path, fp, force):
        self.path, self.fp, self.force = path, fp, force

    def done(self):
        m = os.path.join(self.path, ".done")
        return not self.force and os.path.exists(m) and open(m).read() == self.fp

    def mark(self):
        open(os.path.join(self.path, ".done"), "w").write(self.fp)
        vol.commit()


@app.function(gpu="L4", cpu=8, memory=32768, timeout=3 * 3600, volumes={VOL: vol})
def train(video: bytes = None, prompts=None, steps: int = 7000, scene: str = None,
          downscale: int = 2, num_frames: int = 60, rerun_from: str = None, vote_args: str = "",
          tag_size: float = 0.1, calib_window: str = "", colmap_gpu: bool = False, return_files: bool = True):
    """Run (or resume) the pipeline. Returns {scene, zip: scene.zip bytes, report, warnings, timings}.

    video       raw video bytes; may be None to reuse the scene's stored video
    prompts     {"name": "text prompt"} or ["text prompt", ...]
    scene       cache key; default = hash of the video
    rerun_from  force this stage and everything after it: frames|colmap|train|detect|vote
    vote_args   extra flags for splat_mask_voting.py, e.g. "--thresh 0.4"
    tag_size    AprilTag (36h11) black-square side in meters, for meters_per_unit
    colmap_gpu  SIFT on the GPU (CUDA COLMAP). Off: on IMG_5571 it registered 2/60 frames vs 60/60 on CPU
    calib_window "start,end" seconds: use this stretch for the live camera instead of the auto-detected
                still ending (training frames are not changed). For testing or a failed detection.
    """
    import glob
    import shutil

    import numpy as np
    from plyfile import PlyData

    prompts = _norm_prompts(prompts or {})
    if not prompts:
        raise ValueError("give at least one prompt")
    if video is not None:
        scene = scene or "s_" + hashlib.sha1(video).hexdigest()[:12]
    if not scene:
        raise ValueError("give video bytes or the scene name of an earlier run")
    S = f"{VOL}/scenes/{scene}"
    os.makedirs(S, exist_ok=True)
    vid = f"{S}/video.mov"
    if video is not None:
        sha = hashlib.sha1(video).hexdigest()
        if not (os.path.exists(f"{S}/video.sha1") and open(f"{S}/video.sha1").read() == sha):
            open(vid, "wb").write(video)
            open(f"{S}/video.sha1", "w").write(sha)
            vol.commit()
    if not os.path.exists(vid):
        raise FileNotFoundError(f"scene {scene} has no stored video; pass video bytes")
    sha = open(f"{S}/video.sha1").read()
    force = set(STAGES[STAGES.index(rerun_from):]) if rerun_from else set()
    T, warnings = {}, []

    # ---------------------------------------------------------------- 0. still tail = live camera view
    # The scan ends with the phone set down on the tripod (the live webcam position) with the tag in view.
    # Find that still ending: it is kept out of training and used to register the live camera.
    t = time.time()
    _progress("tail", 0, "finding the still ending")
    st = Stage(f"{S}/tail", _h(sha, "tail-v1", calib_window), "frames" in force)
    if not st.done():
        shutil.rmtree(st.path, ignore_errors=True)
        os.makedirs(st.path)
        if calib_window:
            a_, b_ = (float(x) for x in calib_window.split(","))
            info = {"start_s": a_, "end_s": b_, "manual": True}
        else:
            info = _find_still_tail(vid)
        if info:
            _sh(["ffmpeg", "-loglevel", "error", "-ss", f"{info['start_s'] + 0.2:.2f}", "-to",
                 f"{info['end_s'] - 0.1:.2f}", "-i", vid, "-vf",
                 f"fps={12 / max(info['end_s'] - info['start_s'] - 0.3, 0.5):.3f},"
                 "scale=1920:1920:force_original_aspect_ratio=decrease:force_divisible_by=2",
                 "-q:v", "2", f"{st.path}/t_%03d.jpg"])
            info["n_frames"] = len(glob.glob(f"{st.path}/t_*.jpg"))
        json.dump(info or {}, open(f"{st.path}/tail.json", "w"))
        st.mark()
        T["tail"] = time.time() - t
    tail = json.load(open(f"{st.path}/tail.json"))
    tail_dir = st.path
    if not tail:
        warnings.append("no still ending found in the video (hold the phone still on the tripod for 3-5 s "
                        "at the end), so there is no live camera calibration.")

    # ---------------------------------------------------------------- 1. frames
    t = time.time()
    _progress("frames", 0, "starting")
    orbit_end = tail["start_s"] if tail and not tail.get("manual") else None
    st = Stage(f"{S}/frames", _h(sha, num_frames, orbit_end) if orbit_end else _h(sha, num_frames),
               "frames" in force)
    if not st.done():
        import cv2
        import subprocess
        shutil.rmtree(st.path, ignore_errors=True)
        cand = "/tmp/cand"
        shutil.rmtree(cand, ignore_errors=True)
        os.makedirs(cand)
        os.makedirs(st.path)
        dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                                             "-of", "csv=p=0", vid]))
        if orbit_end:
            dur = max(orbit_end - 0.5, 1.0)
        _sh(["ffmpeg", "-loglevel", "error", "-i", vid, "-t", f"{dur:.2f}", "-vf",
             f"fps={4 * num_frames / dur},scale=1920:1920:force_original_aspect_ratio=decrease:force_divisible_by=2",
             "-q:v", "2", f"{cand}/c_%05d.jpg"])
        cs = sorted(glob.glob(f"{cand}/*.jpg"))
        sharp = [cv2.Laplacian(cv2.imread(p, 0), cv2.CV_64F).var() for p in cs]
        for i, b in enumerate(np.array_split(np.arange(len(cs)), num_frames)):
            shutil.copy(cs[b[np.argmax([sharp[j] for j in b])]], f"{st.path}/f_{i + 1:04d}.jpg")
        print(f"[frames] {dur:.0f}s of orbit, {len(cs)} candidates -> {num_frames} frames")
        st.mark()
        T["frames"] = time.time() - t

    # ---------------------------------------------------------------- 2. colmap
    t = time.time()
    _progress("colmap", 0, "starting")
    st = Stage(f"{S}/proc", _h(st.fp, "colmap-seq-v1") + ("-gpu" if colmap_gpu else ""),
               "colmap" in force or "frames" in T)
    if not st.done():
        work = "/tmp/proc"
        shutil.rmtree(work, ignore_errors=True)
        _sh(["ns-process-data", "images", "--data", f"{S}/frames", "--output-dir", work,
             "--matching-method", "sequential", "--num-downscales", "2"] + ([] if colmap_gpu else ["--no-gpu"]),
            log="/tmp/colmap.log")
        shutil.rmtree(st.path, ignore_errors=True)
        shutil.copytree(work, st.path)
        shutil.copy("/tmp/colmap.log", st.path)
        st.mark()
        T["colmap"] = time.time() - t
    proc = st.path
    tj = json.load(open(f"{proc}/transforms.json"))
    n_reg = len(tj["frames"])
    if n_reg < 0.8 * num_frames:
        warnings.append(f"COLMAP registered only {n_reg}/{num_frames} frames: rescan slower, with more texture/overlap.")
    colmap_fp = st.fp

    # ---------------------------------------------------------------- 3. train + export
    t = time.time()
    _progress("train", 0, "starting")
    st = Stage(f"{S}/splat/s{steps}_d{downscale}", _h(colmap_fp, steps, downscale), "train" in force or "colmap" in T)
    if not st.done():
        local = "/tmp/proc_local"
        shutil.rmtree(local, ignore_errors=True)
        shutil.copytree(proc, local, ignore=shutil.ignore_patterns("colmap"))
        shutil.rmtree("/tmp/outputs", ignore_errors=True)
        _tail_train("/tmp/train.log", steps)
        _sh(["ns-train", "splatfacto", "--data", local, "--output-dir", "/tmp/outputs",
             "--max-num-iterations", str(steps), "--viewer.quit-on-train-completion", "True",
             "--vis", "tensorboard", "nerfstudio-data", "--downscale-factor", str(downscale),
             "--eval-mode", "all"], log="/tmp/train.log")
        T["train"] = time.time() - t
        t2 = time.time()
        cfg = max(glob.glob("/tmp/outputs/**/config.yml", recursive=True), key=os.path.getmtime)
        shutil.rmtree(st.path, ignore_errors=True)
        os.makedirs(st.path)
        _sh(["ns-export", "gaussian-splat", "--load-config", cfg, "--output-dir", st.path], log="/tmp/export.log")
        shutil.copy(os.path.join(os.path.dirname(cfg), "dataparser_transforms.json"), st.path)
        shutil.copy("/tmp/train.log", st.path)
        st.mark()
        T["export"] = time.time() - t2
    splat_dir, train_fp = st.path, st.fp
    n_gauss = PlyData.read(f"{splat_dir}/splat.ply")["vertex"].count

    # ---------------------------------------------------------------- 3b. live camera calibration
    t = time.time()
    calib = None
    if tail:
        _progress("calib", 0, "registering the live camera")
        st = Stage(f"{splat_dir}/calib", _h(train_fp, tail, tag_size, "reg-v1"),
                   "calib" in force or "train" in T)
        if not st.done():
            shutil.rmtree(st.path, ignore_errors=True)
            os.makedirs(st.path)
            try:
                _sh(["python", f"{PIPE}/register_camera.py", "--proc", proc, "--splat-dir", splat_dir,
                     "--frames", tail_dir, "--gpu", "1" if colmap_gpu else "0", "--out", f"{st.path}/camera_calib.json", "--tag-size", str(tag_size),
                     "--source", f"video still ending {tail['start_s']:.1f}-{tail['end_s']:.1f} s"],
                    log=f"{st.path}/register.log")
            except RuntimeError as e:
                print(e)
            st.mark()
            T["calib"] = time.time() - t
        if os.path.exists(f"{st.path}/camera_calib.json"):
            calib = f"{st.path}/camera_calib.json"
            warnings += json.load(open(calib)).get("warnings", [])
        else:
            warnings.append("live camera calibration failed (the still ending did not register into the scan); "
                            "see register.log.")

    # ---------------------------------------------------------------- 4. detect
    t = time.time()
    pj = json.dumps(prompts, sort_keys=True)
    _progress("detect", 0, "starting")
    st = Stage(f"{S}/det/{_h(colmap_fp, pj)}", _h(colmap_fp, pj, "yoloe-11s-v1"), "detect" in force or "colmap" in T)
    if not st.done():
        os.makedirs(st.path, exist_ok=True)
        _sh(["python", f"{PIPE}/detect_prompts.py", "--root", proc, "--prompts", pj, "--conf", "0.1",
             "--weights", f"{WEIGHTS}/yoloe-11s-seg.pt", "--out", f"{st.path}/detections.json"],
            log=f"{st.path}/detect.log", cwd=WEIGHTS)
        json.dump(prompts, open(f"{st.path}/prompts.json", "w"))
        st.mark()
        T["detect"] = time.time() - t
    det = f"{st.path}/detections.json"
    det_fp = st.fp

    # ---------------------------------------------------------------- 5. vote + bundle
    t = time.time()
    _progress("vote", 0, "starting")
    cfp = open(calib).read() if calib else ""
    st = Stage(f"{S}/result/{_h(train_fp, det_fp, vote_args)}", _h(train_fp, det_fp, vote_args, cfp, "vote-v3"),
               "vote" in force or "train" in T or "detect" in T or "calib" in T)
    if not st.done():
        shutil.rmtree(st.path, ignore_errors=True)
        os.makedirs(st.path)
        _sh(f"python {PIPE}/splat_mask_voting.py --root {proc} --splat {splat_dir}/splat.ply "
            f"--out /tmp/voted --dataparser {splat_dir}/dataparser_transforms.json --detections {det} "
            f"--mask-mode sam --sam-weights {WEIGHTS}/mobile_sam.pt {vote_args}",
            log="/tmp/vote.log", cwd=WEIGHTS)
        _bundle("/tmp/voted", st.path, calib)
        shutil.copy("/tmp/vote.log", st.path)
        st.mark()
        T["vote"] = time.time() - t
    res = st.path

    # ---------------------------------------------------------------- report
    inst = json.load(open(f"{res}/instances.json"))
    dets = json.load(open(det))
    report = {"scene": scene, "frames_registered": n_reg, "n_gaussians": int(n_gauss), "steps": steps,
              "downscale": downscale, "frac_seen": inst.get("frac_seen"), "prompts": {}}
    for name, text in prompts.items():
        views = sum(any(d["class"] == name for d in v) for v in dets.values())
        c = inst.get("classes", {}).get(name, {})
        objs = [i for i in inst["instances"] if i["class"] == name]
        report["prompts"][name] = {"prompt": text, "views_detected": views, "seed_votes": c.get("seed_votes", 0),
                                   "relaxed": c.get("relaxed", False),
                                   "objects": {i["name"]: i["n_gaussians"] for i in objs}}
        if views == 0:
            warnings.append(f"'{name}': never detected (prompt \"{text}\"). Try a different prompt, "
                            "or check the object is clearly in the video.")
        elif not objs:
            warnings.append(f"'{name}': detected in {views}/{n_reg} frames but only {c.get('seed_votes', 0)} "
                            "Gaussians voted for it, so no object was extracted. Train longer (more steps, "
                            "downscale 1) or rescan with more views of it.")
        else:
            if views < 5:
                warnings.append(f"'{name}': detected in only {views} frames; the object may be incomplete.")
            if max(i["n_gaussians"] for i in objs) < 500 or c.get("relaxed"):
                warnings.append(f"'{name}': weak result ({max(i['n_gaussians'] for i in objs)} Gaussians"
                                + (", vote cutoff relaxed" if c.get("relaxed") else "")
                                + "); check it in the viewer.")
    if (inst.get("frac_seen") or 1) < 0.4:
        warnings.append(f"only {inst['frac_seen']:.0%} of Gaussians are seen in 3+ frames: the splat has "
                        "many floaters or the scan has thin coverage.")
    report["warnings"] = warnings
    report["timings_s"] = {k: round(v, 1) for k, v in T.items()}
    json.dump(report, open(f"{res}/report.json", "w"), indent=2)
    vol.commit()
    for w in warnings:
        print("WARNING:", w)
    print(json.dumps(report["timings_s"]))

    # scene.zip = the notebook's step-6 bundle, for the web app's Live tab
    import zipfile
    zpath = f"{res}/scene.zip"
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        z.write(f"{res}/background.ply", "background.ply")
        for p in sorted(glob.glob(f"{res}/objects/**/*", recursive=True)) + [f"{res}/live/camera_calib.json", f"{res}/live/calib_overlay.jpg",
                                                                              f"{res}/report.json"]:
            if os.path.isfile(p):
                z.write(p, os.path.relpath(p, res))
    vol.commit()
    _progress("done", 100, "; ".join(warnings) or "ok", warnings=warnings, scene=scene)
    return {"scene": scene, "result_dir": res, "zip": open(zpath, "rb").read() if return_files else None,
            "report": report, "warnings": warnings, "timings": report["timings_s"]}


def _tail_train(log, steps):
    """Background thread: parse ns-train's 'step (xx.xx%)' lines into progress until training ends."""
    import re
    import threading

    def run():
        last = -1
        while True:
            time.sleep(10)
            try:
                txt = open(log, errors="ignore").read()[-20000:]
            except FileNotFoundError:
                continue
            m = re.findall(r"(\d+) \((\d+(?:\.\d+)?)%\)", txt)
            if m and float(m[-1][1]) != last:
                last = float(m[-1][1])
                _progress("train", last, f"step {m[-1][0]}/{steps}")
            if last >= 99.9 or "Saving config" in txt and last >= 99:
                return
            if not threading.main_thread().is_alive():
                return

    threading.Thread(target=run, daemon=True).start()


def _find_still_tail(vid, fps=5.0, still_px=0.6, min_s=1.5, end_slack_s=3.0):
    """Last still stretch of the video (phone on the tripod). Returns {start_s, end_s} or None.

    Motion = median Farneback flow (px at 320 px width) between frames 1/fps apart. The stretch must
    last >= min_s and end within end_slack_s of the video end (stopping the recording may shake it)."""
    import glob
    import shutil

    import cv2
    import numpy as np
    d = "/tmp/motion"
    shutil.rmtree(d, ignore_errors=True)
    os.makedirs(d)
    _sh(["ffmpeg", "-loglevel", "error", "-i", vid, "-vf", f"fps={fps},scale=320:-2,format=gray", f"{d}/m_%05d.png"])
    fr = [cv2.imread(p, 0) for p in sorted(glob.glob(f"{d}/*.png"))]
    if len(fr) < 3:
        return None
    mot = np.array([np.median(np.linalg.norm(cv2.calcOpticalFlowFarneback(
        a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0), axis=2)) for a, b in zip(fr[:-1], fr[1:])])
    still = mot < still_px
    n, end_lim = len(mot), len(mot) - int(end_slack_s * fps)
    i = n - 1
    while i >= 0 and not still[i]:
        i -= 1
    if i < end_lim:
        print(f"[tail] no still ending (last motion values {np.round(mot[-10:], 2).tolist()})")
        return None
    j = i
    while j > 0 and still[j - 1]:
        j -= 1
    start_s, end_s = j / fps, (i + 2) / fps
    print(f"[tail] still from {start_s:.1f} to {end_s:.1f} s (median motion {np.median(mot[j:i + 1]):.2f} px)")
    if end_s - start_s < min_s:
        return None
    return {"start_s": round(start_s, 2), "end_s": round(end_s, 2), "motion_px": float(np.median(mot[j:i + 1]))}


def _bundle(voted, out, calib):
    """background.ply, objects/*.ply (+ recentered), objects/objects.json, live/camera_calib.json."""
    import glob
    import re
    import shutil

    import numpy as np
    from plyfile import PlyData, PlyElement

    for f in ["background.ply", "instances.json", "labeled_debug.ply", "labels.npy"]:
        shutil.copy(f"{voted}/{f}", out)
    obj = f"{out}/objects"
    os.makedirs(f"{obj}/recentered", exist_ok=True)
    mpu = json.load(open(calib)).get("meters_per_unit") if calib else None
    objects = []
    for p in sorted(glob.glob(f"{voted}/objects/*.ply")):
        n = os.path.basename(p)
        shutil.copy(p, obj)
        d = PlyData.read(p)["vertex"].data.copy()
        xyz = np.stack([d["x"], d["y"], d["z"]], 1).astype(np.float64)
        med = np.median(xyz, 0)
        r = np.linalg.norm(xyz - med, axis=1)
        c = xyz[r <= np.percentile(r, 90)].mean(0)
        for k, a in enumerate("xyz"):
            d[a] = (xyz[:, k] - c[k]).astype(d[a].dtype)
        PlyData([PlyElement.describe(d, "vertex")]).write(f"{obj}/recentered/{n}")
        rest = np.eye(4)
        rest[:3, 3] = c
        lo, hi = np.percentile(xyz, [2, 98], axis=0)
        objects.append({"id": n[:-4], "class": re.sub(r"_\d+$", "", n[:-4]), "ply": f"objects/{n}",
                        "ply_recentered": f"objects/recentered/{n}", "n_gaussians": len(xyz),
                        "centroid": c.tolist(), "bbox_min": lo.tolist(), "bbox_max": hi.tolist(),
                        "rest_pose": rest.tolist()})
    json.dump({"frame": "splat", "meters_per_unit": mpu,
               "note": "rest_pose maps the recentered PLY (local) into the splat frame.", "objects": objects},
              open(f"{obj}/objects.json", "w"), indent=2)
    if calib:
        os.makedirs(f"{out}/live", exist_ok=True)
        shutil.copy(calib, f"{out}/live/camera_calib.json")
        ov = os.path.join(os.path.dirname(calib), "calib_overlay.jpg")
        if os.path.exists(ov):
            shutil.copy(ov, f"{out}/live/calib_overlay.jpg")


@app.function(image=modal.Image.debian_slim(python_version="3.11"))
def status(call_id: str):
    """Progress of a spawned train() call. Cheaper from the Mac: modal.Dict.from_name("cis5810-progress")[call_id]."""
    return progress.get(call_id)


@app.local_entrypoint()
def main(prompts: str, video: str = "", scene: str = "", steps: int = 7000, downscale: int = 2,
         num_frames: int = 60, rerun_from: str = "", vote_args: str = "", out: str = "~/scenes",
         tag_size: float = 0.1, calib_window: str = "", colmap_gpu: bool = False, gpu: str = ""):
    data = open(os.path.expanduser(video), "rb").read() if video else None
    t = time.time()
    fn = train.with_options(gpu=gpu) if gpu else train
    r = fn.remote(data, prompts, steps, scene or None, downscale, num_frames, rerun_from or None, vote_args,
                     tag_size, calib_window, colmap_gpu)
    dest = os.path.join(os.path.expanduser(out), r["scene"] + ".zip")
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    open(dest, "wb").write(r["zip"])
    print(json.dumps(r["report"], indent=1))
    print(f"wall {time.time() - t:.0f}s -> {dest}")
