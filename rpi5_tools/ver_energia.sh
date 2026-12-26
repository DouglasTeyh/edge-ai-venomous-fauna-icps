#!/bin/bash
sudo /usr/local/sbin/auto-power-profile.sh --show
if [ "${BENCHMARK_NO_PAUSE:-0}" != "1" ]; then
  read -rp "Pressione ENTER para fechar esta janela..." _
fi
