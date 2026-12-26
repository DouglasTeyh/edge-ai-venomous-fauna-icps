#!/bin/bash
set -euo pipefail

BASE="/home/jair/Desktop/indin2027"
sudo /usr/local/sbin/auto-power-profile.sh --check-only

AFFINITY=$(python3 -c "import json; d=json.load(open('$BASE/power_mode.json')); print(d.get('cpu_affinity','0,1'))")
THREADS=$(python3 -c "import json; d=json.load(open('$BASE/power_mode.json')); print(d.get('threads',2))")

set +e
OMP_NUM_THREADS="$THREADS" taskset -c "$AFFINITY" "$BASE/.venv/bin/python" "$BASE/benchmark_suite.py"
RC=$?
set -e

if [ "$RC" -ne 0 ]; then
  printf "\033[1;31m[ERRO] Benchmark terminou com codigo %s.\033[0m\n" "$RC"
fi

if [ "${BENCHMARK_NO_PAUSE:-0}" != "1" ]; then
  echo ""
  read -rp "Pressione ENTER para fechar esta janela..." _
fi
exit "$RC"
