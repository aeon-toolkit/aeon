#!/usr/bin/env bash
# Periodically record memory, swap, disk, process/thread counts, CPU and pressure.
#
# Usage: monitor.sh <interval_seconds> <log_file>
# Every line goes to stdout (streamed to the job log, so it survives a runner
# that dies mid-step) and to <log_file> (uploaded as an artifact if the job ends).

interval="${1:-15}"
log_file="${2:-monitor.log}"

emit() {
  printf '[mon %s] %s\n' "$(date -u +%H:%M:%S)" "$*" | tee -a "$log_file"
}

prev_cpu=""
while true; do
  # memory and swap (MiB)
  read -r _ mem_total mem_used mem_free _ _ mem_avail < <(free -m | awk '/^Mem:/')
  read -r _ swap_total swap_used swap_free < <(free -m | awk '/^Swap:/')
  emit "mem_used=${mem_used} mem_avail=${mem_avail} mem_total=${mem_total}" \
       "swap_used=${swap_used} swap_total=${swap_total}"

  # overall CPU utilisation since the last sample, from /proc/stat
  read -r _ u n s i w q sq st _ < /proc/stat
  cur_cpu="$((u + n + s + q + sq + st)) $((i + w))"
  if [ -n "$prev_cpu" ]; then
    read -r pb pi <<< "$prev_cpu"
    read -r cb ci <<< "$cur_cpu"
    db=$((cb - pb)); di=$((ci - pi))
    if [ $((db + di)) -gt 0 ]; then
      emit "cpu_busy_pct=$((100 * db / (db + di))) iowait_and_idle_pct=$((100 * di / (db + di)))" \
           "load=$(cut -d' ' -f1-3 /proc/loadavg)"
    fi
  fi
  prev_cpu="$cur_cpu"

  # pressure stall information: time tasks waited on memory, CPU and IO
  for res in memory cpu io; do
    if [ -r "/proc/pressure/$res" ]; then
      emit "psi_${res} $(head -n 1 /proc/pressure/$res)"
    fi
  done

  # swap activity since boot (pages swapped in/out)
  emit "vmstat $(grep -E '^(pswpin|pswpout|oom_kill) ' /proc/vmstat | tr '\n' ' ')"

  # disk usage of the root and workspace filesystems
  emit "disk $(df -m --output=target,used,avail / "${GITHUB_WORKSPACE:-.}" 2>/dev/null \
    | awk 'NR>1 {printf "%s used=%sM avail=%sM; ", $1, $2, $3}')"

  # process and thread counts
  emit "procs=$(ps -e --no-headers | wc -l) threads=$(ps -eL --no-headers | wc -l)"

  # largest Python processes: pid, RSS (MiB), threads, CPU%, elapsed time
  ps -C python,python3 -o pid=,rss=,nlwp=,pcpu=,etime= --sort=-rss 2>/dev/null \
    | head -n 6 \
    | while read -r pid rss nlwp pcpu etime; do
        emit "py pid=${pid} rss=$((rss / 1024))M threads=${nlwp} cpu=${pcpu}% etime=${etime}"
      done

  # largest processes of any kind, to catch non-Python memory users
  emit "top_rss $(ps -eo comm=,rss= --sort=-rss | head -n 4 \
    | awk '{printf "%s=%dM ", $1, $2/1024}')"

  sleep "$interval"
done
