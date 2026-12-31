# Edge-AI Cyber-Physical System for Low-Latency Venomous Fauna Detection

Official artifact repository for the IEEE INDIN paper:

> **Edge-AI Cyber-Physical System for Low-Latency Venomous Fauna Detection on Resource-Constrained Embedded Hardware**  
> José Douglas Tranquilino da Silva, Luis Felipe da Silva de Oliveira, Victor Wanderley Costa de Medeiros, and Thiago Valentim Bezerra

This repository contains the complete training pipeline, Kaggle evaluation logs, EigenCAM/GradCAM explainability scripts, Raspberry Pi 5 (`ECO_LOW_POWER`) power-management tools, and synthetic + 7-video field benchmarks.

![Three-zone Edge-AI cyber-physical architecture](assets/fig_architecture-v3.png)

## Key Contributions

- **Unified 3-Class Leakage-Free Benchmark:** Consolidates 8 public Roboflow Universe datasets (12,000 images; 4,000 per class across `snake`, `scorpion`, and `spider`) with MD5 deduplication and a source-group stratified 70% / 20% / 10% split (`seed=42`).
- **Two-Tiered Hybrid Edge-AI ICPS:** Pairs an OpenCV MOG2 motion gate (`~6.8 ms` on ARM CPU) and a `5 s` static-scene idle-scan timer with on-demand NCNN inference on a power-capped Raspberry Pi 5 (`ECO_LOW_POWER`: `1500 MHz`, 2 threads pinned to cores `0,1`, `900 mA` cap).
- **Controlled Multi-Generation Ablation & XAI Auditing:** Benchmarks YOLOv8n, YOLO11n, and YOLO26n at `416x416` and `640x640`, exported to NCNN, ONNX, OpenVINO, and TFLite, with EigenCAM and GradCAM morphological verification.
- **Offline-Safe Dual Actuation:** Triggers local GPIO siren/strobe alarms regardless of network availability while publishing JSON telemetry over MQTT to an operator safety dashboard.

---

## Test-Split Detection Performance & Model Footprint

| Model@ImgSz | mAP@0.50 | mAP@0.50:0.95 | Precision | Recall | Weight Size (MB) |
|---|---:|---:|---:|---:|---:|
| YOLOv8n@416 | 0.9521 | 0.7606 | 0.9583 | 0.9306 | 6.19 |
| YOLO11n@416 | 0.9534 | 0.7664 | 0.9618 | 0.9258 | 5.23 |
| YOLO26n@416 | 0.9519 | 0.7731 | 0.9716 | 0.9122 | 5.19 |
| YOLOv8n@640 | 0.9532 | 0.7536 | 0.9558 | **0.9330** | 6.22 |
| YOLO11n@640 | 0.9522 | 0.7667 | 0.9642 | 0.9122 | 5.26 |
| **YOLO26n@640** | **0.9565** | **0.7806** | **0.9725** | 0.9187 | **5.22** |

## Exported Runtime Storage Footprint (MB)

| Model@ImgSz | NCNN | ONNX | OpenVINO | TFLite |
|---|---:|---:|---:|---:|
| YOLOv8n@416 | 12.01 | 12.09 | 12.21 | 3.34 |
| YOLO11n@416 | 9.97 | 10.08 | 10.24 | 2.96 |
| YOLO26n@416 | **9.19** | **9.31** | **9.49** | **2.78** |
| YOLOv8n@640 | 12.07 | 12.18 | 12.27 | 3.39 |
| YOLO11n@640 | 10.03 | 10.17 | 10.30 | 3.01 |
| YOLO26n@640 | 9.24 | 9.40 | 9.55 | 2.83 |

---

## Visual Explainability (EigenCAM & GradCAM)

EigenCAM and GradCAM overlays on YOLO26n confirm that predictions are grounded in target morphology (coiled snake body/head, scorpion metasoma/telson/pedipalps, spider cephalothorax/legs) rather than background clutter.

![EigenCAM and GradCAM visual explainability](assets/fig_xai_yolo26n_eigencam_gradcam.png)

---

## Raspberry Pi 5 Benchmarks (`ECO_LOW_POWER`, 1500 MHz, 2 Threads)

### Synthetic Stream (1280x720)

| Model@ImgSz | Mean (ms) | p50 (ms) | p95 (ms) | FPS | RAM (MB) | Max Temp (°C) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n@416 | 53.13 | 49.81 | 73.85 | 18.82 | 328.0 | 52.7 |
| YOLO11n@416 | 46.36 | 46.30 | 46.84 | 21.57 | 349.3 | 54.3 |
| **YOLO26n@416** | **45.23** | **44.50** | **45.69** | **22.11** | **349.3** | **53.8** |
| YOLOv8n@640 | 107.12 | 105.29 | 115.98 | 9.34 | 348.8 | 53.2 |
| YOLO11n@640 | 108.98 | 108.60 | 110.94 | 9.18 | 349.3 | 54.9 |
| YOLO26n@640 | 105.78 | 104.90 | 108.92 | 9.45 | 349.3 | 54.3 |

### Aggregate Field Video Benchmark (7 Videos, 2,010 Frames/Model)

| Model@ImgSz | Mean (ms) | p95 (ms) | FPS | Det. Frames (%) | Peak RAM (MB) | Max Temp (°C) |
|---|---:|---:|---:|---:|---:|---:|
| YOLOv8n@416 | 44.86 | 45.67 | 22.29 | 1,203 (59.9%) | 1,154.6 | 57.6 |
| YOLO11n@416 | 46.08 | 46.38 | 21.70 | 1,109 (55.2%) | 1,173.5 | 58.2 |
| **YOLO26n@416** | **44.31** | **44.57** | **22.57** | 970 (48.3%) | 1,172.9 | **58.2** |
| YOLOv8n@640 | 104.05 | 104.52 | 9.61 | 1,051 (52.3%) | 1,175.2 | 59.3 |
| YOLO11n@640 | 108.96 | 109.33 | 9.18 | 831 (41.3%) | 1,170.8 | 58.7 |
| YOLO26n@640 | 105.35 | 106.25 | 9.49 | 938 (46.7%) | 1,177.0 | 58.7 |

---

## Repository Structure

```text
.
├── assets/                          # Architecture and XAI figures
├── kaggle_results/
│   ├── ieee_artifacts/              # Test metrics, per-class mAP, export sizes
│   └── logs/                        # Dataset stats, env info, per-epoch CSVs & args
├── rpi5_benchmarks/
│   ├── paper_run_20261229/          # Final RPi 5 synthetic + 7-video + MOG2 hybrid logs
│   ├── run_full_rpi5_benchmark.py   # Standalone synthetic + MOG2 benchmark script
│   └── rpi5_*.csv / rpi5_env.json   # Baseline RPi 5 benchmark logs
├── rpi5_tools/
│   ├── auto-power-profile.sh        # ECO_LOW_POWER / FULL_5A power profile manager
│   ├── auto-power-profile.service   # systemd boot service
│   ├── benchmark_suite.py           # Full synthetic + video + MOG2 benchmark suite
│   └── iniciar_benchmark.sh         # One-click launcher with CPU affinity pinning
├── xai/
│   └── generate_xai_pdfs.py         # EigenCAM & GradCAM visualization script
└── yolo_v8_v11_v26_venomous_pests_rpi4.ipynb  # Kaggle training & export notebook
```

## Quick-Start Reproduction

- **Training & Export (Kaggle 2x T4):** Open and run `yolo_v8_v11_v26_venomous_pests_rpi4.ipynb`.
- **XAI Figures:** Set `XAI_BASE_DIR` to the directory containing `weights/` and `images/`, then run:
  ```bash
  python3 xai/generate_xai_pdfs.py
  ```
- **Raspberry Pi 5 Benchmark:**
  ```bash
  bash rpi5_tools/iniciar_benchmark.sh
  ```

## Citation

```bibtex
@inproceedings{silva2027edgeai,
  title     = {Edge-AI Cyber-Physical System for Low-Latency Venomous Fauna Detection on Resource-Constrained Embedded Hardware},
  author    = {Silva, Jos{\'e} Douglas Tranquilino da and Oliveira, Luis Felipe da Silva de and Medeiros, Victor Wanderley Costa de and Bezerra, Thiago Valentim},
  booktitle = {Proc. IEEE International Conference on Industrial Informatics (INDIN)},
  year      = {2027}
}
```
