# Raspberry Pi 5 — Auto Power Profile & Benchmark Suite

Tools for power-aware execution and automated benchmarking on Raspberry Pi 5:

1. **Automatic Power Profile (`auto-power-profile.sh` + `auto-power-profile.service`)**:
   - **`FULL_5A` (5V/5A PSU):** Restores `/boot/firmware/config.txt` to stock (`2.4 GHz`, 4 cores, Bluetooth/PCIe enabled).
   - **`ECO_LOW_POWER` (< 5A PSU or undervoltage):** Enforces `arm_freq=1800`, `dtoverlay=disable-bt`, `dtparam=pciex1=off`, and runtime `1500 MHz` + 2-core pinning (`taskset -c 0,1`) to prevent brownouts and thermal throttling.

2. **Benchmark Suite (`benchmark_suite.py` + `iniciar_benchmark.sh`)**:
   - Runs the `1280x720` synthetic baseline across all 6 NCNN models (`yolov8n`, `yolo11n`, `yolo26n` at `416` and `640`).
   - Evaluates all field videos in `VIDEOS_PARA_TESTAR/` (up to 300 frames/video per model + 100% full-stream MOG2 hybrid pass) and exports structured CSV/JSON logs and `RESUMO.md`.
