# Relatório de Benchmark — Raspberry Pi 5 + YOLO NCNN (INDIN 2027)

- **Data:** 2026-12-29 01:53:38
- **Placa:** Raspberry Pi 5 Model B Rev 1.0
- **Modo de Energia:** `ECO_LOW_POWER` (900 mA, 5.053 V, `throttled=0x50000`)
- **Config Execução:** `1500 MHz`, núcleos `0,1` (`2` threads)

## 1. Baseline Sintético (1280×720)

| Modelo | imgsz | Média (ms) | p50 (ms) | p95 (ms) | FPS | RAM Média (MB) | Temp Máx (°C) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `yolov8n_416_ncnn_model` | 416 | 44.97 | 44.75 | 47.22 | **22.24** | 328.0 | 52.1 |
| `yolov8n_640_ncnn_model` | 640 | 103.34 | 103.37 | 103.73 | **9.68** | 349.5 | 52.7 |
| `yolo11n_416_ncnn_model` | 416 | 45.93 | 45.89 | 46.15 | **21.77** | 350.0 | 52.7 |
| `yolo11n_640_ncnn_model` | 640 | 108.01 | 108.06 | 108.2 | **9.26** | 350.0 | 52.1 |
| `yolo26n_416_ncnn_model` | 416 | 44.06 | 44.04 | 44.34 | **22.69** | 350.0 | 51.6 |
| `yolo26n_640_ncnn_model` | 640 | 104.61 | 104.6 | 105.12 | **9.56** | 350.0 | 52.7 |

## 2. Benchmark por Vídeo (`VIDEOS_PARA_TESTAR`)

| Vídeo | Modelo | Frames | Média (ms) | FPS | Detecções | Snake | Scorpion | Spider | Temp Máx (°C) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 01_snake_galpao_rural.mp4 | `yolov8n_416_ncnn_model` | 300 | 45.3 | **22.08** | 136 | 0 | 134 | 2 | 53.2 |
| 01_snake_galpao_rural.mp4 | `yolov8n_640_ncnn_model` | 300 | 104.36 | **9.58** | 127 | 2 | 125 | 0 | 54.9 |
| 01_snake_galpao_rural.mp4 | `yolo11n_416_ncnn_model` | 300 | 46.67 | **21.43** | 205 | 0 | 204 | 1 | 54.3 |
| 01_snake_galpao_rural.mp4 | `yolo11n_640_ncnn_model` | 300 | 108.76 | **9.19** | 53 | 0 | 49 | 4 | 56.5 |
| 01_snake_galpao_rural.mp4 | `yolo26n_416_ncnn_model` | 300 | 44.57 | **22.44** | 102 | 21 | 81 | 0 | 56.0 |
| 01_snake_galpao_rural.mp4 | `yolo26n_640_ncnn_model` | 300 | 105.01 | **9.52** | 65 | 1 | 64 | 0 | 56.5 |
| 02_snake_cctv_galpao.mp4 | `yolov8n_416_ncnn_model` | 300 | 44.15 | **22.65** | 198 | 198 | 0 | 0 | 56.5 |
| 02_snake_cctv_galpao.mp4 | `yolov8n_640_ncnn_model` | 300 | 103.67 | **9.65** | 0 | 0 | 0 | 0 | 57.1 |
| 02_snake_cctv_galpao.mp4 | `yolo11n_416_ncnn_model` | 300 | 45.02 | **22.21** | 86 | 79 | 7 | 0 | 57.1 |
| 02_snake_cctv_galpao.mp4 | `yolo11n_640_ncnn_model` | 300 | 108.69 | **9.2** | 0 | 0 | 0 | 0 | 57.6 |
| 02_snake_cctv_galpao.mp4 | `yolo26n_416_ncnn_model` | 300 | 43.45 | **23.01** | 0 | 0 | 0 | 0 | 57.6 |
| 02_snake_cctv_galpao.mp4 | `yolo26n_640_ncnn_model` | 300 | 105.05 | **9.52** | 25 | 25 | 0 | 0 | 57.6 |
| 03_snake_folhagem_closeup.mp4 | `yolov8n_416_ncnn_model` | 300 | 44.29 | **22.58** | 236 | 236 | 0 | 0 | 57.1 |
| 03_snake_folhagem_closeup.mp4 | `yolov8n_640_ncnn_model` | 300 | 104.15 | **9.6** | 260 | 258 | 1 | 1 | 57.6 |
| 03_snake_folhagem_closeup.mp4 | `yolo11n_416_ncnn_model` | 300 | 45.54 | **21.96** | 201 | 196 | 0 | 5 | 57.6 |
| 03_snake_folhagem_closeup.mp4 | `yolo11n_640_ncnn_model` | 300 | 109.14 | **9.16** | 266 | 265 | 1 | 0 | 57.6 |
| 03_snake_folhagem_closeup.mp4 | `yolo26n_416_ncnn_model` | 300 | 43.9 | **22.78** | 255 | 255 | 0 | 0 | 57.6 |
| 03_snake_folhagem_closeup.mp4 | `yolo26n_640_ncnn_model` | 300 | 106.02 | **9.43** | 282 | 282 | 0 | 0 | 58.2 |
| 04_scorpion_piso_residencial.mp4 | `yolov8n_416_ncnn_model` | 300 | 45.24 | **22.1** | 143 | 132 | 5 | 6 | 57.1 |
| 04_scorpion_piso_residencial.mp4 | `yolov8n_640_ncnn_model` | 300 | 103.62 | **9.65** | 149 | 99 | 47 | 3 | 58.2 |
| 04_scorpion_piso_residencial.mp4 | `yolo11n_416_ncnn_model` | 300 | 46.4 | **21.55** | 195 | 187 | 8 | 0 | 57.6 |
| 04_scorpion_piso_residencial.mp4 | `yolo11n_640_ncnn_model` | 300 | 108.69 | **9.2** | 109 | 103 | 0 | 6 | 58.2 |
| 04_scorpion_piso_residencial.mp4 | `yolo26n_416_ncnn_model` | 300 | 44.79 | **22.33** | 130 | 112 | 18 | 0 | 57.6 |
| 04_scorpion_piso_residencial.mp4 | `yolo26n_640_ncnn_model` | 300 | 105.26 | **9.5** | 100 | 92 | 6 | 2 | 57.6 |
| 05_scorpion_multiplos_1080p.mp4 | `yolov8n_416_ncnn_model` | 300 | 45.26 | **22.09** | 248 | 17 | 207 | 24 | 57.6 |
| 05_scorpion_multiplos_1080p.mp4 | `yolov8n_640_ncnn_model` | 300 | 104.04 | **9.61** | 257 | 14 | 224 | 19 | 58.2 |
| 05_scorpion_multiplos_1080p.mp4 | `yolo11n_416_ncnn_model` | 300 | 46.61 | **21.45** | 214 | 13 | 191 | 10 | 57.6 |
| 05_scorpion_multiplos_1080p.mp4 | `yolo11n_640_ncnn_model` | 300 | 108.9 | **9.18** | 196 | 11 | 176 | 9 | 58.7 |
| 05_scorpion_multiplos_1080p.mp4 | `yolo26n_416_ncnn_model` | 300 | 44.72 | **22.36** | 210 | 34 | 166 | 10 | 58.2 |
| 05_scorpion_multiplos_1080p.mp4 | `yolo26n_640_ncnn_model` | 300 | 105.27 | **9.5** | 232 | 24 | 203 | 5 | 58.7 |
| 06_scorpion_cimento_externo.mp4 | `yolov8n_416_ncnn_model` | 300 | 44.98 | **22.23** | 81 | 51 | 25 | 5 | 57.6 |
| 06_scorpion_cimento_externo.mp4 | `yolov8n_640_ncnn_model` | 300 | 103.95 | **9.62** | 108 | 53 | 48 | 7 | 59.3 |
| 06_scorpion_cimento_externo.mp4 | `yolo11n_416_ncnn_model` | 300 | 46.41 | **21.55** | 68 | 19 | 44 | 5 | 58.2 |
| 06_scorpion_cimento_externo.mp4 | `yolo11n_640_ncnn_model` | 300 | 108.93 | **9.18** | 22 | 18 | 3 | 1 | 58.7 |
| 06_scorpion_cimento_externo.mp4 | `yolo26n_416_ncnn_model` | 300 | 44.6 | **22.42** | 118 | 44 | 70 | 4 | 57.6 |
| 06_scorpion_cimento_externo.mp4 | `yolo26n_640_ncnn_model` | 300 | 104.95 | **9.53** | 81 | 34 | 47 | 0 | 58.7 |
| 07_spider_armadeira_residencial.mp4 | `yolov8n_416_ncnn_model` | 210 | 44.8 | **22.32** | 208 | 0 | 10 | 198 | 53.2 |
| 07_spider_armadeira_residencial.mp4 | `yolov8n_640_ncnn_model` | 210 | 104.79 | **9.54** | 206 | 0 | 10 | 196 | 54.3 |
| 07_spider_armadeira_residencial.mp4 | `yolo11n_416_ncnn_model` | 210 | 45.86 | **21.81** | 210 | 0 | 17 | 193 | 54.3 |
| 07_spider_armadeira_residencial.mp4 | `yolo11n_640_ncnn_model` | 210 | 109.88 | **9.1** | 195 | 0 | 10 | 185 | 55.4 |
| 07_spider_armadeira_residencial.mp4 | `yolo26n_416_ncnn_model` | 210 | 44.06 | **22.7** | 205 | 0 | 12 | 193 | 55.4 |
| 07_spider_armadeira_residencial.mp4 | `yolo26n_640_ncnn_model` | 210 | 106.1 | **9.42** | 197 | 0 | 6 | 191 | 56.0 |
