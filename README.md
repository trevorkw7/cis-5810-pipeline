# CIS 5810: Gaussian Splatting with 3D Object Movement Detection

Group 19: Jason Chen, Tina Hou, Trevor Kwan

![train pipeline](docs/train_pipeline.png)

Photos + text prompts → Gaussian splat → per-object splats → live object tracking

- [Dataset](https://github.com/trevorkw7/cis-5810-dataset)
- [Architecture diagram](https://excalidraw.com/#room=706fc9b112bf80214fcd,3TwZ52_KI1FAQfQqCq8K9Q)
- [Tracking demo](https://youtu.be/dk4wqrAb-Zc)
- Colab: [midterm demo](https://colab.research.google.com/github/trevorkw7/cis-5810-pipeline/blob/main/notebooks/splat_to_train_midterm_report_demo.ipynb)

| Midterm (T4) | |
|---|---|
| Detection, 62 photos | 4.2 s |
| 3D voting, 3 objects | 21 s |
| Frames tracked | 91/91 |
| Per-photo mAP50, SAM 3 zero-shot | 83.1 |
| Per-photo mAP50, YOLO v3 | 96.7 |

```
notebooks/
  splat_to_train_midterm_report_demo.ipynb   end-to-end demo
  noise_reduce__splat_mask_voting.ipynb      mask voting
  camera_registration.ipynb                  camera registration
  track_objects_and_view.ipynb               object tracking
pythonviewer/
  view_poses.py                              pose viewer
  scene/                                     sample scene
  voted/                                     voting output
docs/train_pipeline.png                      train pipeline
frontend/                                    web app
backend/                                     FastAPI server
proposal/                                    YOLO experiment
```
