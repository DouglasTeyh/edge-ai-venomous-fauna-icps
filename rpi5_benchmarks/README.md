# Raspberry Pi 5 — NCNN & Hybrid MOG2 Benchmark Results

Measured on **Raspberry Pi 5 Model B Rev 1.0** (`aarch64`, Debian Bookworm, kernel `6.12.87+rpt-rpi-2712`) using **NCNN** under `ECO_LOW_POWER` (`1500 MHz`, 2 threads pinned to cores `0,1`, `900 mA` cap).

## Contents

- `paper_run_20261229/`: Complete paper benchmark run (`2026-12-29`):
  - `00_ambiente_e_energia/`: `env_info.json`, `power_status.json`, `config_txt_snapshot.txt`, `execucao.log`
  - `01_benchmark_sintetico/`: `synthetic_summary.csv`, `synthetic_per_frame.csv` (1280x720)
  - `02_benchmark_videos/`: Per-video `models_summary.csv`, `per_frame_detections.csv`, `hybrid_mog2_results.csv`, `hybrid_mog2_summary.json`, `video_metadata.json` across all 7 field videos, plus `todos_os_videos_resumo.csv`
  - `RESUMO.md`: Auto-generated run report
- `run_full_rpi5_benchmark.py`: Standalone synthetic + MOG2 benchmark script
- `rpi5_ncnn_benchmark_summary.csv`, `rpi5_ncnn_benchmark_per_frame.csv`, `rpi5_hybrid_benchmark.csv`, `rpi5_env.json`: Initial baseline run logs
