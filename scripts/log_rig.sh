#!/usr/bin/env bash
# ONE RIG RECORDING: the 4 synchronised cameras AND the IMU, both straight to disk, into
# one directory. Runs ON THE TX2 HOST (it drives docker), not inside a container.
#
#   MOTION_SECONDS=90 LOG_LABEL=run1 ./scripts/log_rig.sh
#   LOG_DIRS="/logs,/logs,/sdlog,/sdlog" MOTION_SECONDS=180 ./scripts/log_rig.sh
#
# TWO CONTAINERS, AND NOTHING PASSES BETWEEN THEM. The IMU needs root + privileged for
# /dev/spidev1.0, /dev/gpiochip* and SCHED_FIFO; the image logger must not hold those. They
# cannot share a container, and they do not need to: each writes its own file. Both stamp
# CLOCK_MONOTONIC, so they are joined offline on the timestamp - no DDS, no discovery.
#
# THE IMU BRACKETS THE CAMERAS, deliberately: started first and stopped last, so every
# camera frame has IMU samples on both sides of it to interpolate between. A frame outside
# the IMU span cannot be used by a VIO at all.
#
# delta_camera_imu IS STILL UNMEASURED (docs/timestamps.md). Both streams are on one clock, so they
# are comparable, but the fixed offset between the exposure midpoint and the IMU data-ready
# edge has never been solved for on this rig. Until a Kalibr cam-IMU run says otherwise,
# treat this as data to CALIBRATE from, not as a calibrated dataset.
set -euo pipefail
cd "$(dirname "$0")/.."

SECS="${MOTION_SECONDS:-90}"
LABEL="${LOG_LABEL:-rig}"
HOST_LOGS="${HOST_LOGS:-/home/nvidia/logs}"     # what /logs is bound to on the host

# The gates (trigger_mode, generator running, polarity), EXPOSURE_US and TRIGGER_FPS from the
# generator, and the nvargus-daemon restart: scripts/rig_preflight.sh, shared with vio_rig.sh.
. scripts/rig_preflight.sh

STAMP=$(date +%Y%m%d_%H%M%S)
DIR="imglog_${LABEL}_${STAMP}"
IMU_NAME="bev_imulog_${STAMP}"
RANGE_NAME="bev_rangelog_${STAMP}"

echo "preflight OK  trigger_mode=1  active_low  ${TRIGGER_FPS} fps  exposure_us=${EXPOSURE_US}"
echo "output ${HOST_LOGS}/${DIR}  (camN.raw + camN.csv + imu0.csv + range0.csv)"
mkdir -p "${HOST_LOGS}/${DIR}"

# The IMU container is started detached and stopped by NAME. `docker stop` sends the
# compose stop_signal (SIGINT), which is what makes imu_node close its CSV - a killed node
# leaves the last line truncated, which a parser reports as corruption.
cleanup() { docker stop -t 20 "$RANGE_NAME" >/dev/null 2>&1 || true
            docker rm -f "$RANGE_NAME"      >/dev/null 2>&1 || true
            docker stop -t 20 "$IMU_NAME"   >/dev/null 2>&1 || true
            docker rm -f "$IMU_NAME"        >/dev/null 2>&1 || true
            range_stream_off; }
trap cleanup EXIT

# THE RANGEFINDER IS OPTIONAL AND MUST NEVER FAIL THE RUN, so this does not gate on it the
# way the IMU does below. It also has to start HERE and not earlier: it takes sole ownership
# of /dev/ttyTHS1, which the preflight above was still using for the generator status. From
# this point until cleanup nothing else may open that port - the range stream and the
# trigger console share it, and two readers steal each other's bytes.
# EXPOSURE_US AND MOTION_SECONDS ARE PASSED TO A SERVICE THAT DOES NOT USE THEM, deliberately.
# `docker compose run <one service>` still interpolates the WHOLE file at parse time, so the
# `capture` service's `${EXPOSURE_US:?...}` aborts the command before rangelog is even looked
# at. The imulog call below has always passed them and worked; this one did not, and the first
# real run recorded cameras and IMU with no range at all. (Same trap as openspec
# retarget-vo-to-imx296-rig 5.0c hit with the `shell` service.)
echo "starting the range logger (sole owner of $TRIG_PORT from here)"
# RANGE_DIV=1 = one reading per trigger edge (20 Hz at the preferred fps). The LIDAR-Lite
# v3 acquisition is 5-20 ms, which fits inside a 50 ms frame; divisor 15 was ~1.3 Hz and
# threw away usable floor-height samples for no bandwidth reason (a row is ~40 bytes).
# NO comments between the backslash-continued lines below - a # ends the whole command
# (same trap as log_raw.sh documented for image_log_direct).
range_err=$(EXPOSURE_US="$EXPOSURE_US" MOTION_SECONDS="$SECS" \
  RANGE_CSV="/logs/${DIR}/range0.csv" TRIG_PORT="$TRIG_PORT" RANGE_DIV="${RANGE_DIV:-1}" \
  docker compose run -d --name "$RANGE_NAME" rangelog 2>&1 >/dev/null) || true
sleep 3
if docker ps --format '{{.Names}}' | grep -qx "$RANGE_NAME"; then
  echo "range logger up (1 reading / ${RANGE_DIV:-1} pulses)"
else
  # Print what actually failed. The old version discarded stderr and then asked docker for the
  # logs of a container that a failed `run` never created, so it reported nothing at all - the
  # reason a missing range channel went unexplained.
  echo "NOTE: the range logger did not start - recording without range." >&2
  [ -n "$range_err" ] && echo "$range_err" | tail -5 >&2
  docker logs "$RANGE_NAME" 2>&1 | tail -5 >&2 || true
fi

# VIO_LINK, when a caller sets it (vio_rig.sh does, with LOG=1), makes the IMU node and the
# capture node ALSO send what they record to the live VIO listening there. The recording is
# the same either way; the VIO's result can then be checked against a replay of this log.
echo "starting the IMU first, so it brackets the cameras"
EXPOSURE_US="$EXPOSURE_US" IMU_CSV="/logs/${DIR}/imu0.csv" IMU_RATE="${IMU_RATE:-200}" \
  VIO_LINK="${VIO_LINK:-}" \
  docker compose run -d --name "$IMU_NAME" imulog >/dev/null
sleep 4
docker ps --format '{{.Names}}' | grep -qx "$IMU_NAME" \
  || fail "the IMU container exited immediately. Its log:
$(docker logs "$IMU_NAME" 2>&1 | tail -20)"
echo "IMU up"

EXPOSURE_US="$EXPOSURE_US" TRIGGER_FPS="$TRIGGER_FPS" \
  LOG_STAMP="$STAMP" LOG_LABEL="$LABEL" \
  LOG_DIR="${LOG_DIR:-/logs}" LOG_DIRS="${LOG_DIRS:-}" \
  IMAGE_LOG_DIRECT="${IMAGE_LOG_DIRECT:-false}" \
  MOTION_SECONDS="$SECS" VIO_LINK="${VIO_LINK:-}" \
  docker compose run --rm -T logonly

echo "cameras done - stopping the IMU and range logger last"
cleanup
trap - EXIT

echo
echo "=== ${HOST_LOGS}/${DIR} ==="
ls -la "${HOST_LOGS}/${DIR}"
if [ -s "${HOST_LOGS}/${DIR}/imu0.csv" ]; then
  echo "imu0.csv: $(grep -vc '^#' "${HOST_LOGS}/${DIR}/imu0.csv") samples"
else
  echo "WARNING: imu0.csv is empty - the IMU produced nothing this run." >&2
fi
# A range channel that produced nothing is a NOTE, not a WARNING: it is the one OPTIONAL
# stream here and the recording is complete without it. Join it to the frames on `pulses`,
# NOT on the timestamp - but read the header inside the file first: `pulses` is the MCU's
# free-running counter and the camera `seq` is Argus's per-session one, so a constant offset
# separates them and this recording does not state it (recoverable from the timestamps to
# about +-1 frame).
if [ -f "${HOST_LOGS}/${DIR}/range0.csv" ]; then
  # `|| echo 0` here was a bug: grep -c exits 1 when it counts zero, so BOTH its own "0" and
  # the echo fired and nrange became "0\n0", which `[ -gt ]` then rejected as a non-integer.
  # Put the fallback on the ASSIGNMENT, not inside the substitution.
  nrange=$(grep -vc '^#' "${HOST_LOGS}/${DIR}/range0.csv" 2>/dev/null) || nrange=0
  if [ "${nrange:-0}" -gt 0 ]; then
    echo "range0.csv: ${nrange} readings"
  else
    echo "NOTE: range0.csv has no readings - rangefinder absent this run."
  fi
else
  echo "NOTE: no range0.csv - the range logger did not run."
fi
