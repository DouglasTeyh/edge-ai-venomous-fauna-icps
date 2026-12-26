# Raspberry Pi 5 — Auto Power Profile & 1-Click Benchmark Suite

Ferramentas instaladas no Raspberry Pi 5 (`/home/jair/Desktop/indin2027/`) para:

1. **Gerenciamento Automático de Energia (`auto-power-profile.sh` + `auto-power-profile.service`)**:
   - **Fonte 5V/5A (27W) normal (`max_current >= 5000 mA`, `EXT5V >= 4.95 V`, sem subtensão):** restaura `/boot/firmware/config.txt` para o padrão de fábrica (`config.txt.stock`: clock nativo até 2.4 GHz, 4 núcleos, Bluetooth ativo e Kit IA Hailo-8/PCIe ativo).
   - **Fonte < 5A ou subtensão:** mantém o modo seguro (`arm_freq=1800`, `dtoverlay=disable-bt`, `dtparam=pciex1=off`, cap de execução em `1.5 GHz` + `2 núcleos` via `taskset -c 0,1`) para evitar throttling e desligamentos bruscos.

2. **Suíte de Benchmark em 1 Clique (`benchmark_suite.py` + `iniciar_benchmark.sh` + `Rodar_Benchmark.desktop`)**:
   - Interface colorida no terminal (`lxterminal`) com barras de progresso, FPS, temperatura e detecções em tempo real.
   - Roda o baseline sintético (1280×720) nos 6 modelos NCNN (`yolov8n`, `yolo11n`, `yolo26n` × `416`/`640`).
   - Processa automaticamente todos os vídeos colocados em `VIDEOS_PARA_TESTAR/` (atalho `COLOCAR_VIDEOS_AQUI` na Desktop):
     - Extrai `video_metadata.json`, roda os 6 modelos NCNN (`models_summary.csv`, `per_frame_detections.csv`) e o pipeline híbrido MOG2 (`hybrid_mog2_results.csv`, `hybrid_mog2_summary.json`, `preview_yolo26n_416.mp4`).
   - Organiza tudo em `RESULTADOS/benchmark_rpi5_YYYYMMDD_HHMMSS/` (com `RESUMO.md`) e gera e valida o arquivo `.zip` final pronto para envio.
