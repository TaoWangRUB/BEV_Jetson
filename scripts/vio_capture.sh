#!/usr/bin/env bash
# The capture node feeding the live VIO. RUNS INSIDE the container
# (docker compose run viocap), started by scripts/vio_rig.sh on the host.
#
# Every frame is halved in the node and sent to `slamrs-lc live` at VIO_LINK. Nothing is
# written to disk and no Image message is published. To record the same run as well, use
# vio_rig.sh with LOG=1: that goes through log_raw.sh, which takes VIO_LINK too.
#
# It runs until it is told to stop (docker stop sends SIGINT), or for MOTION_SECONDS when
# that is set. vio_rig.sh does its own timing and leaves MOTION_SECONDS empty.
set -euo pipefail

: "${EXPOSURE_US:?set EXPOSURE_US to the measured trigger pulse width in us (j106-trigctl.py status)}"
: "${VIO_LINK:?set VIO_LINK to where slamrs-lc live listens, e.g. tcp:127.0.0.1:47800}"
SECS="${MOTION_SECONDS:-}"
EVERY_N="${PUBLISH_EVERY_N:-1}"

# REFUSE A FREE-RUNNING RIG - the backstop log_raw.sh has, for the reason it has it: with
# trigger_mode lost to a reboot the cameras ignore the generator and nothing says so. A VIO
# fed four unsynchronised cameras as one set does not fail either; it is just wrong.
TRIG_SYS=/sys/module/imx296/parameters/trigger_mode
if [ -r "$TRIG_SYS" ] && [ "$(cat "$TRIG_SYS")" != "1" ]; then
  echo "REFUSING: trigger_mode=$(cat "$TRIG_SYS"), expected 1 - the cameras are FREE-RUNNING." >&2
  echo "  On the host:  echo 1 | sudo tee $TRIG_SYS" >&2
  echo "  Set TRIGGER_MODE_OK=1 to run on unsynchronised frames anyway." >&2
  [ "${TRIGGER_MODE_OK:-0}" = "1" ] || exit 1
fi

# Force a decimal point and quote the strings: see log_raw.sh on what ros2 does to a bare
# 16 or a bare auto.
_ae_g=$(awk -v v="${AE_GAIN:-16.0}"  'BEGIN{printf "%.3f", v}')
_ae_d=$(awk -v v="${AE_DGAIN:-1.0}" 'BEGIN{printf "%.3f", v}')
echo "capture -> VIO at ${VIO_LINK}, every ${EVERY_N} trigger edge(s), exposure ${EXPOSURE_US} us"
ros2 run bev_camera argus_capture_node --ros-args \
  -p width:=1456 -p height:=1088 -p fps:=30 \
  -p ae_lock:="\"${AE_LOCK:-auto}\"" \
  -p ae_gain:="[${_ae_g},${_ae_g}]" \
  -p ae_dgain:="[${_ae_d},${_ae_d}]" \
  -p publish_every_n:="$EVERY_N" -p exposure_us:="$EXPOSURE_US" \
  -p vio_link:="\"${VIO_LINK}\"" &
CAP=$!

stop() {
  # Signal the NODE, not the `ros2 run` wrapper: SIGINT to the wrapper does not reach it
  # (log_raw.sh found that out the hard way). -x matches the process name exactly.
  pkill -INT -x argus_capture_node 2>/dev/null || true
  kill -INT "$CAP" 2>/dev/null || true
  for i in $(seq 1 20); do
    pgrep -x argus_capture_node >/dev/null 2>&1 || { echo "capture node exited cleanly after ${i}s"; exit 0; }
    sleep 1
  done
  echo "WARNING: still running after 20s - killing. An Argus session may be leaked." >&2
  pkill -KILL -x argus_capture_node 2>/dev/null || true
  kill -KILL "$CAP" 2>/dev/null || true
  exit 0
}
trap stop INT TERM
if [ -n "$SECS" ]; then
  sleep "$SECS"
  echo "elapsed - stopping"
  stop
fi
wait "$CAP" || true
