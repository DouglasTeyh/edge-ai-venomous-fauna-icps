#!/usr/bin/env python3
import csv
import gc
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
import zipfile
from datetime import datetime
from pathlib import Path

import cv2
import ncnn
import numpy as np
import torch
import ultralytics
from ultralytics import YOLO

BASE_DIR = Path("/home/jair/Desktop/indin2027")
VIDEOS_DIR = BASE_DIR / "VIDEOS_PARA_TESTAR"
RESULTS_ROOT = BASE_DIR / "RESULTADOS"
POWER_MODE_FILE = BASE_DIR / "power_mode.json"

MODELS = [
    ("yolov8n_416_ncnn_model", 416),
    ("yolov8n_640_ncnn_model", 640),
    ("yolo11n_416_ncnn_model", 416),
    ("yolo11n_640_ncnn_model", 640),
    ("yolo26n_416_ncnn_model", 416),
    ("yolo26n_640_ncnn_model", 640),
]
CLASSES = {0: "snake", 1: "scorpion", 2: "spider"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".m4v", ".webm"}
CONF_THRESH = 0.35
MAX_VIDEO_FRAMES_6MODELS = 300
SYNTH_WARMUP = 3
SYNTH_FRAMES = 20
IDLE_SCAN_SEC = 5.0

# ANSI colors
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"
RED = "\033[1;31m"
GREEN = "\033[1;32m"
YELLOW = "\033[1;33m"
BLUE = "\033[1;34m"
MAGENTA = "\033[1;35m"
CYAN = "\033[1;36m"
WHITE = "\033[1;37m"

LOG_FILE = None


def log_plain(msg: str) -> None:
    if LOG_FILE is not None:
        clean = re.sub(r"\x1b\[[0-9;]*m", "", msg)
        LOG_FILE.write(f"[{datetime.now().strftime('%H:%M:%S')}] {clean}\n")
        LOG_FILE.flush()


def cprint(msg: str = "") -> None:
    print(msg, flush=True)
    log_plain(msg)


def progress_bar(idx: int, total: int, width: int = 24, extra: str = "") -> None:
    pct = int((idx / max(total, 1)) * 100)
    filled = int((idx / max(total, 1)) * width)
    bar = f"{GREEN}{'█' * filled}{DIM}{'░' * (width - filled)}{RESET}"
    line = f"\r   [{bar}] {WHITE}{pct:3d}%{RESET} ({idx}/{total}) {extra}"
    sys.stdout.write(line + "   ")
    sys.stdout.flush()
    if idx == total:
        sys.stdout.write("\n")
        sys.stdout.flush()


def cmd_out(cmd: list[str]) -> str:
    try:
        return subprocess.check_output(cmd, text=True).strip()
    except Exception as e:
        return f"ERR: {e}"


def cpu_temp() -> float:
    try:
        out = subprocess.check_output(["vcgencmd", "measure_temp"], text=True)
        return float(out.split("=")[1].split("'")[0])
    except Exception:
        return -1.0


def ram_mb() -> float:
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except Exception:
        pass
    return -1.0


def load_power_mode() -> dict:
    if POWER_MODE_FILE.exists():
        try:
            return json.loads(POWER_MODE_FILE.read_text())
        except Exception:
            pass
    return {
        "mode": "ECO_LOW_POWER",
        "max_current_ma": 0,
        "ext5v_v": 0.0,
        "throttled": "unknown",
        "hailo_detected": False,
        "cpu_affinity": "0,1",
        "threads": 2,
        "freq_mhz": 1500,
        "inter_frame_sleep_s": 0.05,
    }


def banner(power: dict, videos: list[Path]) -> None:
    os.system("clear" if sys.stdout.isatty() else "true")
    cprint(f"{CYAN}======================================================================{RESET}")
    cprint(f"{WHITE}   INDIN 2027 — SUITE DE BENCHMARK RASPBERRY PI 5 (YOLO + NCNN)      {RESET}")
    cprint(f"{CYAN}======================================================================{RESET}")
    if power.get("mode") == "FULL_5A":
        cprint(f"  Energia     : {GREEN}● MODO FULL 5V/5A (Hardware 100% liberado){RESET}")
    else:
        cprint(f"  Energia     : {YELLOW}● MODO SEGURO < 5A (Sem throttling / Sem desligar){RESET}")
    cprint(
        f"  Fonte       : {WHITE}{power.get('max_current_ma', 0)} mA{RESET} | "
        f"5V: {WHITE}{power.get('ext5v_v', 0)} V{RESET} | "
        f"Throttled: {WHITE}{power.get('throttled', '?')}{RESET} | "
        f"Temp: {WHITE}{cpu_temp():.1f} °C{RESET}"
    )
    cprint(
        f"  CPU Exec    : {WHITE}{power.get('freq_mhz', 1500)} MHz{RESET} | "
        f"Nucleos: {WHITE}{power.get('cpu_affinity', '0,1')}{RESET} ({power.get('threads', 2)} threads)"
    )
    cprint(f"  Pasta Videos: {CYAN}{VIDEOS_DIR}{RESET}")
    if videos:
        cprint(f"  Videos ({len(videos)}) : {GREEN}{', '.join(v.name for v in videos)}{RESET}")
    else:
        cprint(f"  Videos (0)  : {YELLOW}Nenhum video encontrado (rodando apenas baseline sintetico){RESET}")
    cprint(f"{CYAN}======================================================================{RESET}\n")


def run_synthetic_baseline(out_dir: Path, sleep_s: float) -> list[dict]:
    cprint(f"{MAGENTA}[ETAPA 1/3] Benchmark Sintetico Baseline (1280x720, 6 modelos NCNN){RESET}")
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    base_frame = rng.integers(0, 255, (720, 1280, 3), dtype=np.uint8)

    summary_rows = []
    per_frame_path = out_dir / "synthetic_per_frame.csv"
    with open(per_frame_path, "w", newline="") as pf:
        pw = csv.writer(pf)
        pw.writerow(["model", "imgsz", "frame_idx", "inf_ms", "ram_mb", "cpu_temp_c"])

        for m_idx, (model_name, imgsz) in enumerate(MODELS, 1):
            cprint(f"  {BLUE}→ [{m_idx}/{len(MODELS)}] {model_name} (imgsz={imgsz}){RESET}")
            model = YOLO(str(BASE_DIR / model_name), task="detect")
            for _ in range(SYNTH_WARMUP):
                model.predict(base_frame, imgsz=imgsz, conf=CONF_THRESH, verbose=False)
                if sleep_s > 0:
                    time.sleep(sleep_s)

            times, rams, temps = [], [], []
            for idx in range(SYNTH_FRAMES):
                t0 = time.perf_counter()
                model.predict(base_frame, imgsz=imgsz, conf=CONF_THRESH, verbose=False)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                r_mb = ram_mb()
                t_c = cpu_temp()
                times.append(inf_ms)
                rams.append(r_mb)
                temps.append(t_c)
                pw.writerow([model_name, imgsz, idx, round(inf_ms, 2), round(r_mb, 1), t_c])
                progress_bar(idx + 1, SYNTH_FRAMES, extra=f"{1000.0/inf_ms:5.1f} FPS | {t_c:.1f}°C")
                if sleep_s > 0:
                    time.sleep(sleep_s)

            arr = np.array(times)
            mean_ms = float(np.mean(arr))
            row = {
                "model": model_name,
                "imgsz": imgsz,
                "mean_ms": round(mean_ms, 2),
                "std_ms": round(float(np.std(arr)), 2),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(np.min(arr)), 2),
                "max_ms": round(float(np.max(arr)), 2),
                "fps": round(1000.0 / mean_ms, 2),
                "ram_mb_mean": round(float(np.mean(rams)), 1),
                "ram_mb_max": round(float(np.max(rams)), 1),
                "cpu_temp_max_c": round(float(np.max(temps)), 1),
                "throttled": cmd_out(["vcgencmd", "get_throttled"]),
            }
            summary_rows.append(row)
            cprint(f"    {GREEN}✓ Media: {row['mean_ms']} ms ({row['fps']} FPS) | Temp max: {row['cpu_temp_max_c']} °C{RESET}")
            del model
            gc.collect()
            time.sleep(0.3)

    with open(out_dir / "synthetic_summary.csv", "w", newline="") as sf:
        sw = csv.DictWriter(sf, fieldnames=list(summary_rows[0].keys()))
        sw.writeheader()
        sw.writerows(summary_rows)
    cprint("")
    return summary_rows


def extract_sampled_frames(video_path: Path, max_frames: int) -> tuple[dict, list[tuple[int, np.ndarray]]]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir o video: {video_path}")

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    codec = "".join([chr((fourcc_int >> 8 * i) & 0xFF) for i in range(4)]).strip("\x00")

    # Count actual frames if container metadata is missing/zero
    all_indices = None
    if total_frames > 0:
        if total_frames <= max_frames:
            target_set = set(range(total_frames))
        else:
            target_set = set(np.linspace(0, total_frames - 1, max_frames, dtype=int).tolist())
    else:
        target_set = None

    sampled = []
    idx = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if target_set is None:
            if idx < max_frames:
                sampled.append((idx, frame))
        elif idx in target_set:
            sampled.append((idx, frame))
        idx += 1
    cap.release()

    actual_total = idx
    meta = {
        "file_name": video_path.name,
        "size_mb": round(video_path.stat().st_size / (1024 * 1024), 2),
        "width": width,
        "height": height,
        "fps": round(fps, 2),
        "total_frames": actual_total,
        "duration_sec": round(actual_total / fps, 2) if fps > 0 else 0.0,
        "codec": codec or "unknown",
        "sampled_frames_6models": len(sampled),
    }
    return meta, sampled


def benchmark_single_video(video_path: Path, vid_out_dir: Path, sleep_s: float) -> tuple[dict, list[dict]]:
    vid_out_dir.mkdir(parents=True, exist_ok=True)
    meta, sampled_frames = extract_sampled_frames(video_path, MAX_VIDEO_FRAMES_6MODELS)
    with open(vid_out_dir / "video_metadata.json", "w") as f:
        json.dump(meta, f, indent=2)

    cprint(
        f"  {CYAN}Video:{RESET} {WHITE}{meta['file_name']}{RESET} | "
        f"{meta['width']}x{meta['height']} @ {meta['fps']}fps | "
        f"{meta['total_frames']} frames ({meta['duration_sec']}s) | "
        f"Amostra 6 modelos: {len(sampled_frames)} frames"
    )

    model_summaries = []
    det_path = vid_out_dir / "per_frame_detections.csv"
    with open(det_path, "w", newline="") as df:
        dw = csv.writer(df)
        dw.writerow(["model", "imgsz", "frame_idx", "ts_sec", "inf_ms", "num_detections", "detections"])

        for m_idx, (model_name, imgsz) in enumerate(MODELS, 1):
            cprint(f"    {BLUE}→ [{m_idx}/{len(MODELS)}] {model_name}{RESET}")
            model = YOLO(str(BASE_DIR / model_name), task="detect")
            # Warmup on first frame
            model.predict(sampled_frames[0][1], imgsz=imgsz, conf=CONF_THRESH, verbose=False)

            times, rams, temps, confs = [], [], [], []
            class_counts = {"snake": 0, "scorpion": 0, "spider": 0}
            frames_with_det = 0
            total_det = 0

            n_samp = len(sampled_frames)
            for pos, (f_idx, frame) in enumerate(sampled_frames, 1):
                t0 = time.perf_counter()
                res = model.predict(frame, imgsz=imgsz, conf=CONF_THRESH, verbose=False)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                r_mb = ram_mb()
                t_c = cpu_temp()

                boxes = res[0].boxes
                dets = []
                for b in boxes:
                    cls_name = CLASSES.get(int(b.cls[0]), f"cls{int(b.cls[0])}")
                    conf_val = float(b.conf[0])
                    dets.append(f"{cls_name}:{conf_val:.2f}")
                    confs.append(conf_val)
                    if cls_name in class_counts:
                        class_counts[cls_name] += 1
                if dets:
                    frames_with_det += 1
                    total_det += len(dets)

                times.append(inf_ms)
                rams.append(r_mb)
                temps.append(t_c)
                ts_sec = round(f_idx / meta["fps"], 3) if meta["fps"] > 0 else 0.0
                dw.writerow([model_name, imgsz, f_idx, ts_sec, round(inf_ms, 2), len(dets), "|".join(dets)])

                det_preview = "|".join(dets[:2]) if dets else "-"
                progress_bar(pos, n_samp, extra=f"{1000.0/inf_ms:4.1f} FPS | {t_c:.1f}°C | det:{det_preview}")
                if sleep_s > 0:
                    time.sleep(sleep_s)

            arr = np.array(times)
            mean_ms = float(np.mean(arr))
            row = {
                "video": meta["file_name"],
                "model": model_name,
                "imgsz": imgsz,
                "frames_tested": n_samp,
                "mean_ms": round(mean_ms, 2),
                "std_ms": round(float(np.std(arr)), 2),
                "p50_ms": round(float(np.percentile(arr, 50)), 2),
                "p95_ms": round(float(np.percentile(arr, 95)), 2),
                "min_ms": round(float(np.min(arr)), 2),
                "max_ms": round(float(np.max(arr)), 2),
                "fps": round(1000.0 / mean_ms, 2),
                "ram_mb_mean": round(float(np.mean(rams)), 1),
                "ram_mb_max": round(float(np.max(rams)), 1),
                "cpu_temp_max_c": round(float(np.max(temps)), 1),
                "throttled": cmd_out(["vcgencmd", "get_throttled"]),
                "total_detections": total_det,
                "frames_with_detections": frames_with_det,
                "snake_count": class_counts["snake"],
                "scorpion_count": class_counts["scorpion"],
                "spider_count": class_counts["spider"],
                "avg_conf": round(float(np.mean(confs)), 3) if confs else 0.0,
            }
            model_summaries.append(row)
            cprint(
                f"      {GREEN}✓ {row['fps']} FPS ({row['mean_ms']} ms) | "
                f"Detecções: {total_det} (snake:{class_counts['snake']} scorp:{class_counts['scorpion']} spider:{class_counts['spider']}){RESET}"
            )
            del model
            gc.collect()
            time.sleep(0.3)

    with open(vid_out_dir / "models_summary.csv", "w", newline="") as sf:
        sw = csv.DictWriter(sf, fieldnames=list(model_summaries[0].keys()))
        sw.writeheader()
        sw.writerows(model_summaries)

    # Free sampled frames before full-video MOG2 hybrid pass
    del sampled_frames
    gc.collect()

    # Hybrid MOG2 + Idle Scan pass over 100% of frames + annotated preview MP4
    cprint(f"    {MAGENTA}→ Pipeline Hibrido MOG2 (yolo26n_416, 100% dos frames + preview MP4){RESET}")
    model = YOLO(str(BASE_DIR / "yolo26n_416_ncnn_model"), task="detect")
    fgbg = cv2.createBackgroundSubtractorMOG2(history=300, varThreshold=25, detectShadows=False)
    cap = cv2.VideoCapture(str(video_path))
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    preview_path = vid_out_dir / "preview_yolo26n_416.mp4"
    writer = cv2.VideoWriter(str(preview_path), fourcc, meta["fps"], (meta["width"], meta["height"]))

    last_scan_ts = -IDLE_SCAN_SEC
    total_frames = max(meta["total_frames"], 1)
    hyb_inf_times = []
    triggered_motion = 0
    triggered_idle = 0
    hyb_dets_total = 0
    last_boxes = []

    with open(vid_out_dir / "hybrid_mog2_results.csv", "w", newline="") as hf:
        hw = csv.writer(hf)
        hw.writerow(["frame_idx", "video_ts_sec", "triggered_by", "inf_ms", "ram_mb", "cpu_temp_c", "detections"])

        f_idx = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            v_ts = f_idx / meta["fps"] if meta["fps"] > 0 else f_idx * 0.033
            motion = np.count_nonzero(fgbg.apply(cv2.resize(frame, (320, 180)))) > 800
            trig = None
            if motion:
                trig = "motion"
                triggered_motion += 1
            elif (v_ts - last_scan_ts) >= IDLE_SCAN_SEC:
                trig = "idle"
                triggered_idle += 1

            annotated = frame.copy()
            if trig is not None:
                last_scan_ts = v_ts
                t0 = time.perf_counter()
                res = model.predict(frame, imgsz=416, conf=CONF_THRESH, verbose=False)
                inf_ms = (time.perf_counter() - t0) * 1000.0
                hyb_inf_times.append(inf_ms)
                dets = []
                last_boxes = []
                for b in res[0].boxes:
                    x1, y1, x2, y2 = [int(v) for v in b.xyxy[0].tolist()]
                    cls_name = CLASSES.get(int(b.cls[0]), f"cls{int(b.cls[0])}")
                    conf_val = float(b.conf[0])
                    dets.append(f"{cls_name}:{conf_val:.2f}")
                    last_boxes.append((x1, y1, x2, y2, cls_name, conf_val))
                hyb_dets_total += len(dets)
                hw.writerow([f_idx, round(v_ts, 3), trig, round(inf_ms, 2), round(ram_mb(), 1), cpu_temp(), "|".join(dets)])
                if sleep_s > 0:
                    time.sleep(sleep_s)

            for (x1, y1, x2, y2, cls_name, conf_val) in last_boxes:
                cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(annotated, f"{cls_name} {conf_val:.2f}", (x1, max(20, y1 - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

            status_txt = f"MOG2: {trig or 'skip'} | Inf: {len(hyb_inf_times)}/{f_idx+1}"
            cv2.putText(annotated, status_txt, (16, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            writer.write(annotated)
            f_idx += 1
            if f_idx % 5 == 0 or f_idx == total_frames:
                progress_bar(min(f_idx, total_frames), total_frames, extra=f"inf:{len(hyb_inf_times)}/{f_idx}")

    cap.release()
    writer.release()
    del model
    gc.collect()

    total_inf = len(hyb_inf_times)
    saved_pct = round((1.0 - (total_inf / max(f_idx, 1))) * 100.0, 1)
    hyb_summary = {
        "video": meta["file_name"],
        "total_frames": f_idx,
        "inferences_executed": total_inf,
        "triggered_motion": triggered_motion,
        "triggered_idle": triggered_idle,
        "inferences_saved_pct": saved_pct,
        "mean_inf_ms": round(float(np.mean(hyb_inf_times)), 2) if hyb_inf_times else 0.0,
        "total_detections": hyb_dets_total,
    }
    with open(vid_out_dir / "hybrid_mog2_summary.json", "w") as f:
        json.dump(hyb_summary, f, indent=2)
    cprint(
        f"      {GREEN}✓ MOG2 concluido: {total_inf}/{f_idx} inferencias "
        f"({saved_pct}% economizadas) | preview salvo{RESET}\n"
    )
    return meta, model_summaries


def write_summary_md(run_dir: Path, power: dict, env_info: dict, synth_rows: list[dict], all_vid_rows: list[dict]) -> None:
    lines = [
        "# Relatório de Benchmark — Raspberry Pi 5 + YOLO NCNN (INDIN 2027)",
        "",
        f"- **Data:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- **Placa:** {env_info.get('board_model', 'Raspberry Pi 5')}",
        f"- **Modo de Energia:** `{power.get('mode')}` ({power.get('max_current_ma')} mA, {power.get('ext5v_v')} V, `throttled={power.get('throttled')}`)",
        f"- **Config Execução:** `{power.get('freq_mhz')} MHz`, núcleos `{power.get('cpu_affinity')}` (`{power.get('threads')}` threads)",
        "",
        "## 1. Baseline Sintético (1280×720)",
        "",
        "| Modelo | imgsz | Média (ms) | p50 (ms) | p95 (ms) | FPS | RAM Média (MB) | Temp Máx (°C) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in synth_rows:
        lines.append(
            f"| `{r['model']}` | {r['imgsz']} | {r['mean_ms']} | {r['p50_ms']} | {r['p95_ms']} | **{r['fps']}** | {r['ram_mb_mean']} | {r['cpu_temp_max_c']} |"
        )

    if all_vid_rows:
        lines += [
            "",
            "## 2. Benchmark por Vídeo (`VIDEOS_PARA_TESTAR`)",
            "",
            "| Vídeo | Modelo | Frames | Média (ms) | FPS | Detecções | Snake | Scorpion | Spider | Temp Máx (°C) |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ]
        for r in all_vid_rows:
            lines.append(
                f"| {r['video']} | `{r['model']}` | {r['frames_tested']} | {r['mean_ms']} | **{r['fps']}** | {r['total_detections']} | {r['snake_count']} | {r['scorpion_count']} | {r['spider_count']} | {r['cpu_temp_max_c']} |"
            )

    (run_dir / "RESUMO.md").write_text("\n".join(lines) + "\n")


def main() -> int:
    global LOG_FILE
    power = load_power_mode()
    sleep_s = float(power.get("inter_frame_sleep_s", 0.05))
    torch.set_num_threads(int(power.get("threads", 2)))

    videos = sorted([p for p in VIDEOS_DIR.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXTS])
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"benchmark_rpi5_{ts}"
    run_dir = RESULTS_ROOT / run_name
    env_dir = run_dir / "00_ambiente_e_energia"
    synth_dir = run_dir / "01_benchmark_sintetico"
    videos_out_dir = run_dir / "02_benchmark_videos"
    env_dir.mkdir(parents=True, exist_ok=True)
    LOG_FILE = open(env_dir / "execucao.log", "w")

    banner(power, videos)

    board_model = Path("/proc/device-tree/model").read_bytes().rstrip(b"\x00").decode(errors="ignore") if Path("/proc/device-tree/model").exists() else "Raspberry Pi 5"
    env_info = {
        "board_model": board_model,
        "uname": platform.uname()._asdict(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "ultralytics": ultralytics.__version__,
        "ncnn": getattr(ncnn, "__version__", "installed"),
        "cv2": cv2.__version__,
        "arm_clock_hz": cmd_out(["vcgencmd", "measure_clock", "arm"]),
        "throttled_start": cmd_out(["vcgencmd", "get_throttled"]),
        "cpu_temp_start_c": cpu_temp(),
        "power_mode": power,
    }
    (env_dir / "env_info.json").write_text(json.dumps(env_info, indent=2))
    (env_dir / "power_status.json").write_text(json.dumps(power, indent=2))
    if Path("/boot/firmware/config.txt").exists():
        shutil.copy2("/boot/firmware/config.txt", env_dir / "config_txt_snapshot.txt")

    synth_rows = run_synthetic_baseline(synth_dir, sleep_s)

    cprint(f"{MAGENTA}[ETAPA 2/3] Benchmark nos Videos ({len(videos)} encontrados){RESET}")
    all_vid_rows = []
    if videos:
        videos_out_dir.mkdir(parents=True, exist_ok=True)
        for v_idx, v_path in enumerate(videos, 1):
            cprint(f"  {YELLOW}=== Video {v_idx}/{len(videos)}: {v_path.name} ==={RESET}")
            _, vid_rows = benchmark_single_video(v_path, videos_out_dir / v_path.stem, sleep_s)
            all_vid_rows.extend(vid_rows)

        with open(videos_out_dir / "todos_os_videos_resumo.csv", "w", newline="") as vf:
            vw = csv.DictWriter(vf, fieldnames=list(all_vid_rows[0].keys()))
            vw.writeheader()
            vw.writerows(all_vid_rows)
    else:
        cprint(f"  {YELLOW}Nenhum video em {VIDEOS_DIR} — etapa pulada.{RESET}\n")

    cprint(f"{MAGENTA}[ETAPA 3/3] Gerando RESUMO.md e compactando em ZIP...{RESET}")
    write_summary_md(run_dir, power, env_info, synth_rows, all_vid_rows)

    zip_path = RESULTS_ROOT / f"{run_name}.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for file_path in sorted(run_dir.rglob("*")):
            if file_path.is_file():
                zf.write(file_path, arcname=f"{run_name}/{file_path.relative_to(run_dir)}")

    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise RuntimeError(f"ZIP corrompido no arquivo: {bad}")

    zip_mb = zip_path.stat().st_size / (1024 * 1024)
    cprint(f"\n{GREEN}======================================================================{RESET}")
    cprint(f"{GREEN}   BENCHMARK CONCLUIDO COM SUCESSO!                                   {RESET}")
    cprint(f"{GREEN}======================================================================{RESET}")
    cprint(f"  Pasta organizada : {WHITE}{run_dir}{RESET}")
    cprint(f"  Arquivo ZIP final: {CYAN}{zip_path}{RESET} ({zip_mb:.2f} MB)")
    cprint(f"  Throttled final  : {WHITE}{cmd_out(['vcgencmd', 'get_throttled'])}{RESET} | Temp: {WHITE}{cpu_temp():.1f} °C{RESET}")
    cprint(f"{GREEN}======================================================================{RESET}\n")
    LOG_FILE.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
