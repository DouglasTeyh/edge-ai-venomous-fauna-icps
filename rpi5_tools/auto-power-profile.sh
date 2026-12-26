#!/bin/bash
set -euo pipefail

STOCK_CFG="/boot/firmware/config.txt.stock"
LIVE_CFG="/boot/firmware/config.txt"
MODE_JSON="/home/jair/Desktop/indin2027/power_mode.json"
GUARD_FILE="/var/lib/auto-power-reboot-guard"

ACTION="check"
SIMULATE_5A=0
for arg in "$@"; do
  case "$arg" in
    --on-boot) ACTION="boot" ;;
    --check-only) ACTION="check" ;;
    --show) ACTION="show" ;;
    --simulate-5a) SIMULATE_5A=1 ;;
  esac
done

read_metrics() {
  python3 - <<'PY'
import json, os, re, struct, subprocess

max_cur = 0
p = "/proc/device-tree/chosen/power/max_current"
if os.path.exists(p):
    raw = open(p, "rb").read()
    if len(raw) >= 4:
        max_cur = struct.unpack(">I", raw[:4])[0]

ext5v = 0.0
try:
    adc = subprocess.check_output(["vcgencmd", "pmic_read_adc"], text=True)
    m = re.search(r"EXT5V_V\s+volt\(\d+\)=([0-9.]+)V", adc)
    if m:
        ext5v = float(m.group(1))
except Exception:
    pass

throttled_str = "0x0"
throttled_int = 0
try:
    out = subprocess.check_output(["vcgencmd", "get_throttled"], text=True).strip()
    throttled_str = out.split("=")[1]
    throttled_int = int(throttled_str, 16)
except Exception:
    pass

hailo = os.path.exists("/dev/hailo0")
print(f"{max_cur} {ext5v:.3f} {throttled_str} {throttled_int} {1 if hailo else 0}")
PY
}

read -r MAX_CUR EXT5V THROTTLED_STR THROTTLED_INT HAILO_PRESENT <<< "$(read_metrics)"

IS_5A=0
if [ "$SIMULATE_5A" -eq 1 ]; then
  IS_5A=1
  MAX_CUR=5000
  EXT5V="5.150"
  THROTTLED_STR="0x0"
  THROTTLED_INT=0
else
  UV_FLAG=$(( THROTTLED_INT & 0x10001 ))
  OK_VOLT=$(python3 -c "print(1 if float('$EXT5V') >= 4.95 else 0)")
  if [ "$MAX_CUR" -ge 5000 ] && [ "$OK_VOLT" -eq 1 ] && [ "$UV_FLAG" -eq 0 ]; then
    IS_5A=1
  fi
fi

if [ "$IS_5A" -eq 1 ]; then
  TARGET_MODE="FULL_5A"
  CPU_AFFINITY="0-3"
  THREADS=4
  FREQ_MHZ=2400
  SLEEP_S="0.0"
else
  TARGET_MODE="ECO_LOW_POWER"
  CPU_AFFINITY="0,1"
  THREADS=2
  FREQ_MHZ=1500
  SLEEP_S="0.05"
fi

TMP_CFG=$(mktemp)
cp "$STOCK_CFG" "$TMP_CFG"
if [ "$TARGET_MODE" = "ECO_LOW_POWER" ]; then
  cat <<'ECO' >> "$TMP_CFG"

# BEGIN AUTO_POWER_ECO
arm_freq=1800
dtoverlay=disable-bt
dtparam=pciex1=off
# END AUTO_POWER_ECO
ECO
fi

if [ "$SIMULATE_5A" -eq 1 ]; then
  echo "=== SIMULATE_5A DRY-RUN ==="
  echo "TARGET_MODE=$TARGET_MODE MAX_CUR=${MAX_CUR}mA EXT5V=${EXT5V}V THROTTLED=$THROTTLED_STR"
  echo "Generated config.txt matches stock: $(cmp -s "$TMP_CFG" "$STOCK_CFG" && echo YES || echo NO)"
  rm -f "$TMP_CFG"
  exit 0
fi

CFG_CHANGED=0
if ! cmp -s "$TMP_CFG" "$LIVE_CFG"; then
  cp "$TMP_CFG" "$LIVE_CFG"
  CFG_CHANGED=1
fi
rm -f "$TMP_CFG"

# Apply runtime CPU ceiling immediately
if [ -f /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq ]; then
  if [ "$TARGET_MODE" = "FULL_5A" ]; then
    MAX_SYS=$(cat /sys/devices/system/cpu/cpufreq/policy0/cpuinfo_max_freq 2>/dev/null || echo 2400000)
    echo "$MAX_SYS" > /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq || true
  else
    echo 1500000 > /sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq || true
  fi
fi

mkdir -p "$(dirname "$MODE_JSON")"
cat <<JSON > "$MODE_JSON"
{
  "mode": "$TARGET_MODE",
  "max_current_ma": $MAX_CUR,
  "ext5v_v": $EXT5V,
  "throttled": "$THROTTLED_STR",
  "hailo_detected": $([ "$HAILO_PRESENT" -eq 1 ] && echo "true" || echo "false"),
  "cpu_affinity": "$CPU_AFFINITY",
  "threads": $THREADS,
  "freq_mhz": $FREQ_MHZ,
  "inter_frame_sleep_s": $SLEEP_S,
  "config_changed": $([ "$CFG_CHANGED" -eq 1 ] && echo "true" || echo "false"),
  "checked_at": "$(date -Is)"
}
JSON
chown jair:jair "$MODE_JSON" 2>/dev/null || true

if [ "$ACTION" = "show" ]; then
  if [ "$TARGET_MODE" = "FULL_5A" ]; then
    printf "\033[1;32m==================================================\033[0m\n"
    printf "\033[1;32m  ENERGIA: MODO FULL (FONTE 5V/5A DETECTADA)\033[0m\n"
    printf "\033[1;32m==================================================\033[0m\n"
  else
    printf "\033[1;33m==================================================\033[0m\n"
    printf "\033[1;33m  ENERGIA: MODO SEGURO (FONTE < 5A / REDUZIDO)\033[0m\n"
    printf "\033[1;33m==================================================\033[0m\n"
  fi
  printf "  Corrente USB-PD : %s mA\n" "$MAX_CUR"
  printf "  Tensao 5V       : %s V\n" "$EXT5V"
  printf "  Throttled       : %s\n" "$THROTTLED_STR"
  printf "  Kit IA (Hailo)  : %s\n" "$([ "$HAILO_PRESENT" -eq 1 ] && echo 'Ativo (/dev/hailo0)' || echo 'Desativado/Ausente')"
  printf "  Benchmark cfg   : %s MHz | %s nucleos (taskset %s)\n" "$FREQ_MHZ" "$THREADS" "$CPU_AFFINITY"
  if [ "$CFG_CHANGED" -eq 1 ]; then
    printf "\033[1;36m  Aviso: /boot/firmware/config.txt atualizado; reinicie para aplicar overlays.\033[0m\n"
  fi
  echo ""
fi

if [ "$ACTION" = "boot" ] && [ "$CFG_CHANGED" -eq 1 ]; then
  LAST_GUARD=""
  [ -f "$GUARD_FILE" ] && LAST_GUARD=$(cat "$GUARD_FILE" 2>/dev/null || true)
  if [ "$LAST_GUARD" != "$TARGET_MODE" ]; then
    echo "$TARGET_MODE" > "$GUARD_FILE"
    sync
    systemctl reboot
  fi
fi
