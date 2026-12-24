#!/usr/bin/env bash
# Raw 4-camera image log. RUNS INSIDE the container (docker compose run --rm logonly).
#
# THE SPLIT IS NO LONGER NEEDED IF THE USB3 SSD IS ON J3. Measured 2026-09-23, all four
# cameras at 30 fps onto /ssdlog alone, 120 s:
#   3513 complete 4-camera sets   99.91%   29.974 Hz   max intra-set skew 1.0 us
#   writer queue max 0/64, dropped 0, no USB disconnect, fsck clean after 21 GB
# The queue never held a single frame: 181 MB/s against 354 MB/s of measured write. So on
# this target prefer `LOG_DIR=/ssdlog` at the full 30 fps over both the split and the
# drop to 20 fps - both of those exist only because eMMC/SD could not take 190 MB/s.
# (J3 SuperSpeed needs the j106usb3j3 boot entry AND the rewired cable - see that README.)
#
# WHY RAW, AND WHY SPLIT ACROSS TARGETS. Measured on this board 2026-09-02:
#   ros2 bag record            6-7 fps   38-46 MB/s   <- the writer, not DDS (>=142 MB/s)
#   raw direct write           29.7 fps  190 MB/s     <- storage-bound, which is where it belongs
# and no single target absorbs 190 MB/s: eMMC 136, SD 62.6, RAM holds ~21 s. So for a full
# minute the cameras are SPLIT - 2 to eMMC, 1 to the SD, 1 to RAM - and each target stays
# inside its own measured limit.
#
# BUT LOWER THE TRIGGER FIRST IF 30 fps IS NOT ITSELF THE REQUIREMENT. Four cameras at
# 20 fps is ~127 MB/s, which fits eMMC's measured 136 MB/s with ALL FOUR on one target -
# no split, no SD, no RAM staging, no copy-off step. Measured over 60 s, 2026-09-03:
#   30 fps, LOG_DIRS=/logs,/logs,/sdlog,/ramlog   97.2% complete sets  28.74 Hz
#   20 fps, LOG_DIR=/logs                         99.9% complete sets  19.93 Hz
# Neither drops anything in the writer queues (max depth 1 of 64). At 20 fps what remains is
# ONE brief global stall roughly every 80 s - all four cameras miss the same 1-3 edges at
# once - plus a startup transient (see below). Measured across 5.5 min of 20 fps runs:
# 60 s had none, 90 s had one, 180 s had two. A single short run showing 100% is luck, not
# proof; quote the rate, not one run.
#
# WHAT 30 fps ON ONE TARGET ACTUALLY COSTS, since that is the mistake worth naming:
#   30 fps, LOG_DIR=/logs (all four)             95.4% complete sets  27.71 Hz  (2026-09-05)
# 190 MB/s onto a 136 MB/s device. It fits on disk, so the space check passed it happily -
# which is why there is now a BANDWIDTH gate below as well.
#
# AND THE STARTUP TRANSIENT IS NOW SKIPPED RATHER THAN RECORDED (log_warmup_ms, default
# 500 ms). Measured 2026-09-05 at 20 fps over 58 s on one target: every missed trigger edge
# in the whole run was inside the first 0.15 s - cam1 missed seq 3-4, cam2 2-3, cam3 2,
# cam4 none - and steady state missed NOT ONE edge on any camera. So the residual 0.2% was
# entirely the four Argus streams coming up ~170 ms apart, and the node now waits for all
# four plus a settle before it writes the first image. The frame CSVs still record the
# skipped edges with image=0, so frame accounting is unchanged.
#
# THAT RESIDUAL IS STORAGE BANDWIDTH, and it is worth knowing before chasing it elsewhere.
# Decimating the IMAGES 10x (PUBLISH_EVERY_N=10, ~12.7 MB/s instead of 126.7) while the frame
# CSV still records every trigger edge gave ZERO stalls in 118 s. So it scales with write
# rate, not with Argus, the driver or the trigger.
#
# DO NOT REACH FOR IMAGE_LOG_DIRECT HERE. O_DIRECT removes the page cache that is smoothing
# these writes, and eMMC cannot take 126.7 MB/s without it: all four direct on eMMC pinned
# the writer queue at 64/64 and dropped 661 frames in 90 s, and on the 2-eMMC/2-SD split the
# SD pair dropped 45. The 136 MB/s eMMC figure is a BUFFERED number. Direct I/O helps at
# 30 fps where the split spreads the load; at 20 fps on one target it is strictly worse.
#
# The 30 fps figure is NOT the same kind of number, and lowering the trigger is the honest
# fix rather than a preference. Its losses are absent for the first 30 s and then continuous
# to the end, spread uniformly rather than on any period - the signature of the split
# saturating, not of a stall: by then tmpfs is holding well over a gigabyte of cam4 and the
# eMMC pair has a minute of writeback behind it. 30 fps of four cameras is 190 MB/s against
# 136+62.6 of real device bandwidth plus RAM that has to be given back afterwards. It works,
# and it degrades over the length of the run.
#
# Set the trigger with `j106-trigctl.py --port /dev/ttyTHS1 fps 20` and tell the space check
# about it with TRIGGER_FPS=20 - it cannot read the generator from inside the container.
#
#   LOG_DIR=/ssdlog MOTION_SECONDS=120 log_raw.sh          # all four at 30 fps, preferred
#   LOG_DIRS="/logs,/logs,/sdlog,/ramlog" MOTION_SECONDS=60 log_raw.sh
#   TRIGGER_FPS=20 LOG_DIR=/logs MOTION_SECONDS=60 log_raw.sh   # all four, one target
#   LOG_DIR=/ramlog MOTION_SECONDS=10 log_raw.sh          # single target, all four
set -euo pipefail

: "${EXPOSURE_US:?set EXPOSURE_US to the measured trigger pulse width in us (j106-trigctl.py status)}"
SECS="${MOTION_SECONDS:-60}"
LABEL="${LOG_LABEL:-run}"
EVERY_N="${PUBLISH_EVERY_N:-1}"
# LOG_STAMP lets a caller PIN the directory name. log_rig.sh needs it: the IMU runs in a
# separate container and has to be told the same directory, which it cannot guess from here.
STAMP="${LOG_STAMP:-$(date +%Y%m%d_%H%M%S)}"
BYTES_PER_FRAME=$((1456 * 1088))
# The frame rate is the TRIGGER's, and this script cannot see the generator - the serial
# port is on the host, not in this container. So it has to be told. Getting it wrong only
# mis-sizes the space check, but in the direction that refuses a run that would have fit:
# at a 20 fps trigger the 30 fps default asked for 15228 MB of a 15809 MB disk to write 7.3 GB.
TRIG_FPS="${TRIGGER_FPS:-30}"
EFF_FPS=$((TRIG_FPS / EVERY_N))

# REFUSE A FREE-RUNNING RIG. trigger_mode does not survive a reboot or a power cycle, and
# losing it is SILENT: the generator keeps pulsing, the cameras ignore it and free-run, and
# the log looks fine until you measure set skew and find milliseconds where there should be
# microseconds. That cost a whole A/B run on 2026-09-03 - the board had been power-cycled
# between setting the rig up and recording, and the "regression" being measured was just
# four unsynchronised cameras.
#
# scripts/log_rig.sh gates on all of this properly (it can also reach the generator, which
# this script cannot - trigctl lives on the host, not in the container). This is the
# backstop for anyone invoking `docker compose run logonly` directly, which has no gate
# of its own. /sys is visible in the container, so the one check that matters is free.
TRIG_SYS=/sys/module/imx296/parameters/trigger_mode
if [ -r "$TRIG_SYS" ] && [ "$(cat "$TRIG_SYS")" != "1" ]; then
  echo "REFUSING: trigger_mode=$(cat "$TRIG_SYS"), expected 1 - the cameras are FREE-RUNNING" >&2
  echo "  and nothing in the log would say so. On the host:" >&2
  echo "    echo 1 | sudo tee $TRIG_SYS" >&2
  echo "  Set TRIGGER_MODE_OK=1 to record unsynchronised frames anyway." >&2
  [ "${TRIGGER_MODE_OK:-0}" = "1" ] || exit 1
fi

# One base path per camera; a single LOG_DIR fans out to all four.
IFS=',' read -r -a BASES <<< "${LOG_DIRS:-${LOG_DIR:-/logs}}"
[ "${#BASES[@]}" -eq 1 ] && BASES=("${BASES[0]}" "${BASES[0]}" "${BASES[0]}" "${BASES[0]}")
[ "${#BASES[@]}" -eq 4 ] || { echo "give 1 or 4 paths in LOG_DIRS; got ${#BASES[@]}" >&2; exit 1; }

# Space check PER TARGET, counting how many cameras land on each. +40% because startup and
# shutdown make a run longer than MOTION_SECONDS - asking for 15 s once produced 21.5 s and
# overran a tmpfs mid-write.
DIRS=""
declare -A SEEN
for i in 0 1 2 3; do
  D="${BASES[$i]}/imglog_${LABEL}_${STAMP}"
  mkdir -p "$D"
  DIRS="${DIRS:+$DIRS,}$D"
  SEEN[${BASES[$i]}]=$(( ${SEEN[${BASES[$i]}]:-0} + 1 ))
done
for base in "${!SEEN[@]}"; do
  n=${SEEN[$base]}
  need=$(( SECS * EFF_FPS * n * BYTES_PER_FRAME * 14 / 10 / 1048576 ))
  free=$(df -Pm "$base" | awk 'NR==2{print $4}')
  rate=$(( EFF_FPS * n * BYTES_PER_FRAME / 1048576 ))
  printf "  %-28s %d cam  ~%d MB/s  needs %d MB, %d MB free\n" "$base" "$n" "$rate" "$need" "$free"
  [ "$free" -ge "$need" ] || { echo "REFUSING: $base has $free MB free, needs ~$need MB." >&2; exit 1; }

  # AND GATE ON BANDWIDTH, NOT ONLY ON SPACE. Space was the only check here, so the
  # commonest mistake sailed straight through: all four cameras at 30 fps onto /logs is
  # 190 MB/s against eMMC's measured 136, which fits on disk easily and then quietly loses
  # trigger edges. Measured 2026-09-05 that way: 95.4% complete sets. The same rig at 20 fps
  # on the same single target loses nothing outside the startup transient.
  #
  # These are the MEASURED buffered write rates of the bind mounts (docker-compose.yml), not
  # datasheet figures. /ramlog is tmpfs so bandwidth is not its limit - capacity is, and the
  # space check above already covers that.
  case "$base" in
    /ramlog*) cap=400 ;;
    /sdlog*)  cap=62  ;;
    /ssdlog*) cap=340 ;;
    /logs*)   cap=136 ;;
    *)        cap=0   ;;
  esac
  if [ "$cap" -gt 0 ] && [ "$rate" -gt "$cap" ]; then
    echo "REFUSING: $base would take ~${rate} MB/s from $n camera(s) but measures ~${cap} MB/s." >&2
    echo "  It would fit on disk and still drop trigger edges, which is the failure this" >&2
    echo "  check exists to prevent. Two honest fixes, in order of preference:" >&2
    echo "    1. Lower the trigger:  j106-trigctl.py --port /dev/ttyTHS1 fps 20" >&2
    echo "       then re-run with TRIGGER_FPS=20. Four cameras at 20 fps is ~127 MB/s and" >&2
    echo "       fits this target with all four on it." >&2
    echo "    2. Split the cameras:  LOG_DIRS=\"/logs,/logs,/sdlog,/ramlog\"" >&2
    echo "       which keeps each target inside its own limit at 30 fps." >&2
    echo "  Set LOG_BANDWIDTH_OK=1 to record anyway and accept the loss." >&2
    [ "${LOG_BANDWIDTH_OK:-0}" = "1" ] || exit 1
    echo "  LOG_BANDWIDTH_OK=1 - proceeding, and expect incomplete sets." >&2
  fi
done

# Writeback settings matter for runs over ~30 s and are NOT the container's to set - they
# live on the host, in /etc/sysctl.d/60-bev-writeback.conf. Measured over 60 s: 97.4%
# complete 4-camera sets with continuous writeback against 95.8% on the kernel defaults,
# because the default 785 MB dirty threshold lets ~4 s of log accumulate and then flushes it
# in a burst that stalls the capture thread. Warn rather than fail: a short run is unaffected.
if [ "$SECS" -gt 30 ] && [ "$(cat /proc/sys/vm/dirty_bytes 2>/dev/null || echo 0)" = "0" ]; then
  echo "NOTE: host writeback is at kernel defaults; runs over ~30 s lose noticeably more"
  echo "      complete sets. See /etc/sysctl.d/60-bev-writeback.conf on the board."
fi

# CAP THE QUEUE BY MEMORY, NOT BY FRAME COUNT.
#
# The depth is per camera, so the real cost is depth x 4 x 1.584 MB. WRITE_QUEUE_DEPTH=600
# asked for 3.8 GB of buffers on a 7.7 GB board and took it down hard - unreachable on both
# interfaces, needing a power cycle. Under O_DIRECT the queues actually fill (there is no
# page cache absorbing the writes), so the worst case is not hypothetical.
#
# Leave RESERVE_MB for the kernel, Argus NVMM buffers and the container, and clamp.
RESERVE_MB="${RESERVE_MB:-2560}"
AVAIL_MB=$(free -m | awk '/^Mem:/{print $7}')
FRAME_MB=$(( BYTES_PER_FRAME / 1048576 + 1 ))
MAX_DEPTH=$(( (AVAIL_MB - RESERVE_MB) / (4 * FRAME_MB) ))
[ "$MAX_DEPTH" -lt 8 ] && MAX_DEPTH=8
if [ "${WRITE_QUEUE_DEPTH:-64}" -gt "$MAX_DEPTH" ]; then
  echo "queue depth ${WRITE_QUEUE_DEPTH} would need ~$(( WRITE_QUEUE_DEPTH * 4 * FRAME_MB )) MB;"
  echo "  only ${AVAIL_MB} MB available and ${RESERVE_MB} MB reserved - clamping to ${MAX_DEPTH}"
  WRITE_QUEUE_DEPTH="$MAX_DEPTH"
fi
echo "queue depth ${WRITE_QUEUE_DEPTH:-64} (~$(( ${WRITE_QUEUE_DEPTH:-64} * 4 * FRAME_MB )) MB of buffers)"

echo "recording ${SECS}s at ${EFF_FPS} fps -> $DIRS"

# NO COMMENTS INSIDE THE CONTINUATION BELOW. A `#` line between two backslash-continued
# lines does not comment "just that line" - bash joins the continuation first, so the `#`
# ends the whole command there and the remaining lines become a separate command. That is
# not theoretical: a comment sat above -p image_log_direct from 2026-09-02 to 2026-09-03 and
# silently dropped all three log-dir parameters, leaving `-p image_log_dir:=... &` as its own
# (failing, backgrounded) command. The node then ran in the FOREGROUND with no image log at
# all, so the script never reached its own `sleep`/`stop` - a 20 s run captured 9308 sets
# over five minutes and wrote zero bytes, while every rate and skew line looked perfect.
#
# On image_log_direct: the inner quotes force a STRING. ros2 parses a bare true/false as a
# bool, and this parameter takes a per-camera list ("true,true,false,false"), so a bool kills
# startup with InvalidParameterTypeException.
#
# On fps:=30 being hardcoded while TRIGGER_FPS may be 20: this parameter selects the ARGUS
# SENSOR MODE, and under an external trigger the sensor emits one frame per pulse regardless.
# Verified 2026-09-03 - a 20 fps trigger against fps:=30 logged 1158 frames per camera in
# 58.7 s (19.61 Hz) with 99.5% complete sets. TRIGGER_FPS is for the space check only.
# GAIN. Under external trigger the exposure is the trigger pulse width, so gain is the
# only brightness control the board has - and it is pinned at 16x analog x 4x digital,
# 64x total, because AE hunts on gain when it cannot reach its main actuator (4.7). That
# clamp cured the hunt and the LEVEL was never revisited: it is most of why a sunlit room
# clips at 4.986 ms. AE_GAIN/AE_DGAIN make it brackettable without editing the node
# (retarget-vo-to-imx296-rig 5.11a). Defaults match the node, so nothing changes silently.
# Force a decimal point: the node declares these as double_array, and `AE_GAIN=4` would
# otherwise render as [4,4] and abort the node with
#   InvalidParameterTypeException: parameter 'ae_gain' ... expected [double_array] got
#   [integer_array]
# which kills the capture AFTER it has announced the log directory, so it reads as a
# capture failure rather than a typo.
_ae_g=$(awk -v v="${AE_GAIN:-16.0}"  'BEGIN{printf "%.3f", v}')
_ae_d=$(awk -v v="${AE_DGAIN:-1.0}" 'BEGIN{printf "%.3f", v}')
# VIO_LINK: also send every logged frame, halved, to the live VIO listening there
# (scripts/vio_rig.sh with LOG=1). An array, added whole at the END of the continuation
# below - see the warning above about what a line in the middle of it would do. The inner
# quotes force a string: tcp:127.0.0.1:47800 is not something to leave to a YAML parser.
LINK_ARGS=()
[ -n "${VIO_LINK:-}" ] && LINK_ARGS=(-p vio_link:="\"${VIO_LINK}\"")
ros2 run bev_camera argus_capture_node --ros-args \
  -p width:=1456 -p height:=1088 -p fps:=30 \
  -p ae_lock:="\"${AE_LOCK:-auto}\"" \
  -p ae_gain:="[${_ae_g},${_ae_g}]" \
  -p ae_dgain:="[${_ae_d},${_ae_d}]" \
  -p publish_every_n:="$EVERY_N" -p exposure_us:="$EXPOSURE_US" \
  -p write_queue_depth:="${WRITE_QUEUE_DEPTH:-64}" \
  -p image_log_direct:="\"${IMAGE_LOG_DIRECT:-false}\"" \
  -p image_log_dir:="$DIRS" -p frame_log_dir:="${BASES[0]}/imglog_${LABEL}_${STAMP}" \
  "${LINK_ARGS[@]}" &
CAP=$!

# LET THE WRITE QUEUES DRAIN BEFORE KILLING ANYTHING.
#
# The node's destructor joins the writer threads, so a clean SIGINT flushes whatever is
# still queued. Killing on a fixed short timer instead would discard up to
# write_queue_depth frames per camera AND leave the index disagreeing with the .raw - the
# same class of silent truncation this logger already had once.
#
# The wait is generous but still bounded: the worst case is a full queue draining at the
# slowest device's rate, which for depth 400 on eMMC is under 20 s. If it has not exited by
# then something is genuinely stuck and a kill is the right answer.
DRAIN_MAX="${DRAIN_MAX:-120}"
stop() {
  # Signal the NODE, not the `ros2 run` wrapper. SIGINT to the wrapper does not reach the
  # node: with the old 8 s kill that went unnoticed, but once the drain window was widened
  # to 120 s the node simply kept capturing for two minutes, overflowed every queue and
  # dropped 2805 frames. -x matches the process NAME exactly, so it cannot match this
  # script's own command line the way `pkill -f` would.
  pkill -INT -x argus_capture_node 2>/dev/null || true
  kill -INT "$CAP" 2>/dev/null || true
  for i in $(seq 1 "$DRAIN_MAX"); do
    pgrep -x argus_capture_node >/dev/null 2>&1 || { echo "writers drained, node exited cleanly after ${i}s"; exit 0; }
    [ "$i" = 5 ] && echo "draining write queues..."
    sleep 1
  done
  echo "WARNING: still running after ${DRAIN_MAX}s - killing. The log may be truncated." >&2
  pkill -KILL -x argus_capture_node 2>/dev/null || true
  kill -KILL "$CAP" 2>/dev/null || true
  exit 0
}
trap stop INT TERM
sleep "$SECS"
echo "elapsed - stopping"
stop
