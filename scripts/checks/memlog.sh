#!/usr/bin/env bash
# memlog.sh <out.csv> [seconds]: one sample a second of MemAvailable (GiB), memory pressure (PSI some
# avg10), GPU temperature (C) and power (W), for watching a model load or a long test. Stops by itself.
set -u
out=$1; secs=${2:-900}
echo "t,mem_avail_gib,psi_some_avg10,gpu_temp_c,gpu_power_w" > "$out"
end=$(( $(date +%s) + secs ))
while [ "$(date +%s)" -lt "$end" ]; do
  avail=$(awk '/MemAvailable/ {printf "%.2f", $2/1048576}' /proc/meminfo)
  psi=$(awk '/^some/ {split($2, a, "="); print a[2]}' /proc/pressure/memory)
  gpu=$(nvidia-smi --query-gpu=temperature.gpu,power.draw --format=csv,noheader,nounits 2>/dev/null | tr -d ' ')
  echo "$(date +%s),$avail,$psi,$gpu" >> "$out"
  sleep 1
done
