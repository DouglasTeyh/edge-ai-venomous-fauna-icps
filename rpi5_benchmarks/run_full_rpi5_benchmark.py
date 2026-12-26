import csv
import gc
import json
import os
import platform
import subprocess
import time
import cv2
import numpy as np
import torch
import ultralytics
import ncnn
from ultralytics import YOLO

torch.set_num_threads(2)
BASE_DIR = '/home/jair/Desktop/indin2027'
os.chdir(BASE_DIR)

MODELS = [
    ('yolov8n_416_ncnn_model', 416),
    ('yolov8n_640_ncnn_model', 640),
    ('yolo11n_416_ncnn_model', 416),
    ('yolo11n_640_ncnn_model', 640),
    ('yolo26n_416_ncnn_model', 416),
    ('yolo26n_640_ncnn_model', 640),
]
WARMUP = 3
N_FRAMES = 20
CONF = 0.35
CLASSES = {0: 'snake', 1: 'scorpion', 2: 'spider'}

def cmd_out(cmd):
    try:
        return subprocess.check_output(cmd, text=True).strip()
    except Exception as e:
        return f'ERR: {e}'

def cpu_temp():
    try:
        return float(subprocess.check_output(['vcgencmd', 'measure_temp'], text=True).split('=')[1].split("'")[0])
    except Exception:
        return -1.0

def ram_mb():
    with open('/proc/self/status') as f:
        for line in f:
            if line.startswith('VmRSS:'):
                return int(line.split()[1]) / 1024.0
    return -1.0

board_model = open('/proc/device-tree/model', 'rb').read().rstrip(b'\x00').decode(errors='ignore') if os.path.exists('/proc/device-tree/model') else 'unknown'
arm_freq_cfg = [l.strip() for l in open('/boot/firmware/config.txt') if 'arm_freq' in l] if os.path.exists('/boot/firmware/config.txt') else []
scaling_max = open('/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq').read().strip() if os.path.exists('/sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq') else 'unknown'

env_info = {
    'board_model': board_model,
    'uname': platform.uname()._asdict(),
    'python': platform.python_version(),
    'torch': torch.__version__,
    'ultralytics': ultralytics.__version__,
    'ncnn': getattr(ncnn, '__version__', 'installed'),
    'cv2': cv2.__version__,
    'cpu_affinity': '0,1 (2 cores)',
    'omp_num_threads': 2,
    'scaling_max_freq_khz': scaling_max,
    'arm_clock_hz': cmd_out(['vcgencmd', 'measure_clock', 'arm']),
    'throttled_start': cmd_out(['vcgencmd', 'get_throttled']),
    'cpu_temp_start_c': cpu_temp(),
    'config_arm_freq': arm_freq_cfg,
    'warmup': WARMUP,
    'measured_frames': N_FRAMES,
    'input_resolution': '1280x720',
}
with open('rpi5_env.json', 'w') as f:
    json.dump(env_info, f, indent=2)

rng = np.random.default_rng(42)
base_frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)

summary_rows = []
with open('rpi5_ncnn_benchmark_per_frame.csv', 'w', newline='') as pf:
    pw = csv.writer(pf)
    pw.writerow(['model', 'imgsz', 'frame_idx', 'inf_ms', 'ram_mb', 'cpu_temp_c'])

    for model_name, imgsz in MODELS:
        print(f'Benchmarking {model_name} (imgsz={imgsz})...', flush=True)
        model = YOLO(model_name, task='detect')
        for _ in range(WARMUP):
            model.predict(base_frame, imgsz=imgsz, conf=CONF, verbose=False)
            time.sleep(0.05)

        times, rams, temps = [], [], []
        for idx in range(N_FRAMES):
            t0 = time.perf_counter()
            model.predict(base_frame, imgsz=imgsz, conf=CONF, verbose=False)
            inf_ms = (time.perf_counter() - t0) * 1000.0
            r_mb = ram_mb()
            t_c = cpu_temp()
            times.append(inf_ms)
            rams.append(r_mb)
            temps.append(t_c)
            pw.writerow([model_name, imgsz, idx, round(inf_ms, 2), round(r_mb, 1), t_c])
            time.sleep(0.05)

        arr = np.array(times)
        mean_ms = float(np.mean(arr))
        row = {
            'model': model_name,
            'imgsz': imgsz,
            'mean_ms': round(mean_ms, 2),
            'std_ms': round(float(np.std(arr)), 2),
            'p50_ms': round(float(np.percentile(arr, 50)), 2),
            'p95_ms': round(float(np.percentile(arr, 95)), 2),
            'min_ms': round(float(np.min(arr)), 2),
            'max_ms': round(float(np.max(arr)), 2),
            'fps': round(1000.0 / mean_ms, 2),
            'ram_mb_mean': round(float(np.mean(rams)), 1),
            'ram_mb_max': round(float(np.max(rams)), 1),
            'cpu_temp_max_c': round(float(np.max(temps)), 1),
            'throttled': cmd_out(['vcgencmd', 'get_throttled']),
        }
        summary_rows.append(row)
        print('SUMMARY:', row, flush=True)
        del model
        gc.collect()
        time.sleep(0.5)

with open('rpi5_ncnn_benchmark_summary.csv', 'w', newline='') as sf:
    sw = csv.DictWriter(sf, fieldnames=list(summary_rows[0].keys()))
    sw.writeheader()
    sw.writerows(summary_rows)

print('Running hybrid MOG2 pipeline benchmark...', flush=True)
model = YOLO('yolo26n_416_ncnn_model', task='detect')
fgbg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
last_scan = 0.0
IDLE_SCAN_SEC = 2.0

with open('rpi5_hybrid_benchmark.csv', 'w', newline='') as hf:
    hw = csv.writer(hf)
    hw.writerow(['frame_idx', 'ts', 'triggered_by', 'inf_ms', 'ram_mb', 'cpu_temp_c', 'detections'])
    for i in range(80):
        frame = np.full((720, 1280, 3), 60, dtype=np.uint8)
        if 20 <= i < 50:
            cv2.rectangle(frame, (100 + (i - 20) * 15, 250), (220 + (i - 20) * 15, 370), (0, 220, 0), -1)
        now = time.time()
        motion = np.count_nonzero(fgbg.apply(cv2.resize(frame, (320, 180)))) > 800
        if motion or (now - last_scan >= IDLE_SCAN_SEC):
            last_scan = now
            t0 = time.perf_counter()
            res = model.predict(frame, imgsz=416, conf=CONF, verbose=False)
            inf_ms = (time.perf_counter() - t0) * 1000.0
            dets = [f"{CLASSES.get(int(b.cls[0]))}:{float(b.conf[0]):.2f}" for b in res[0].boxes]
            hw.writerow([i, round(now, 2), 'motion' if motion else 'idle', round(inf_ms, 2), round(ram_mb(), 1), cpu_temp(), '|'.join(dets)])
        time.sleep(0.03)

print('BENCHMARK_DONE')
