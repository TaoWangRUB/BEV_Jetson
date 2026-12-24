#!/usr/bin/env bash
# THE LIVE VIO ON THE RIG: the 4 cameras and the IMU into slam-rs as they are captured, a
# pose out for every set it tracks. Runs ON THE TX2 HOST (it drives docker and the VIO).
#
#   ./scripts/vio_rig.sh                                         # until Ctrl-C
#   MOTION_SECONDS=60 ./scripts/vio_rig.sh                       # a defined run
#   LOG=1 MOTION_SECONDS=90 LOG_LABEL=walk1 ./scripts/vio_rig.sh # and record the raw log too
#
# THREE PROCESSES AND ONE SOCKET, NOT ONE ROS GRAPH. The VIO is `slamrs-lc live` from the
# slamrs-vio repo: a host binary, because its GPU lane needs the host's Vulkan driver. The
# capture node and the IMU node stay in their containers and send it frames and samples
# over a socket (their vio_link parameter) - not over DDS, for the reason the image log
# does not use DDS either: four cameras of images do not survive the trip on this board.
# What the socket carries is in slamrs-vio's docs/live-link.md.
#
# START IT WITH THE RIG AT REST, THEN MOVE. While the rig lies still the VIO waits ("the rig
# lies still: the VIO starts when it moves") and starts on the last camera set before the
# rig moves; held still in a hand it starts at once. Its gyro bias, gravity and start
# attitude are measured over the two seconds before that set. From a moving rig it does not
# start; it says so and waits. It waits because the four cameras barely overlap: depth comes
# from motion, and a VIO started on a rig left lying sees its position creep (0.1-0.3 m in
# ten seconds on the walk logs; on the bench it ran away). For a bench check that needs
# poses from a standing rig: VIO_ARGS="--gpu --start still" - the position then creeps, by
# centimetres in daylight and by metres in a dim room. That is the standing rig, not the
# plumbing: what such a run shows is the rates and the pose age.
#
# LOG=1 RECORDS THE SAME RUN: it hands over to log_rig.sh with VIO_LINK set, so the frames
# and samples that reach the VIO are the ones that reach the disk. A replay of that log
# (slamrs-lc replay) is then the reference the live result is checked against. It costs the
# disk's share of the board, so the live numbers of such a run are not the VIO alone.
#
# Where things are:
#   SLAMRS_VIO_DIR  the slamrs-vio deployment (bin/slamrs-lc, config/slamrs/)
#                   default /media/nvidia/workspace/slamrs-vio
#   VIO_ARGS        extra arguments of `slamrs-lc live`, default --gpu
#   VIO_LINK        the socket, default tcp:127.0.0.1:47800
#   output          $SLAMRS_VIO_DIR/out/live_<label>_<stamp>/: live.log, slamrs_vio.csv,
#                   live_sets.csv, live_summary.json
set -euo pipefail
cd "$(dirname "$0")/.."

SECS="${MOTION_SECONDS:-0}"                 # 0 = until Ctrl-C
LABEL="${LOG_LABEL:-rig}"
VIO_DIR="${SLAMRS_VIO_DIR:-/media/nvidia/workspace/slamrs-vio}"
export VIO_LINK="${VIO_LINK:-tcp:127.0.0.1:47800}"
VIO_ARGS="${VIO_ARGS:---gpu}"
STAMP=$(date +%Y%m%d_%H%M%S)
OUT="${VIO_OUT:-$VIO_DIR/out/live_${LABEL}_${STAMP}}"
IMU_NAME="bev_vioimu_${STAMP}"
CAP_NAME="bev_viocap_${STAMP}"
fail() { echo "REFUSING: $*" >&2; exit 1; }

VIO_BIN="${VIO_BIN:-}"
for c in "$VIO_DIR/bin/slamrs-lc" "$VIO_DIR/rust/target/release/slamrs-lc"; do
  if [ -z "$VIO_BIN" ] && [ -x "$c" ]; then VIO_BIN="$c"; fi
done
[ -n "$VIO_BIN" ] || fail "no slamrs-lc under $VIO_DIR (bin/ or rust/target/release/).
  Deploy it from a slamrs-vio checkout: scripts/deploy_tx2.sh"
[ -f "$VIO_DIR/config/slamrs/bev_calib_s2.json" ] \
  || fail "no config/slamrs/bev_calib_s2.json under $VIO_DIR - the VIO has no calibration"

VIO_PID=""
TAIL_PID=""
summary() {
  echo
  echo "=== $OUT ==="
  if [ -f "$OUT/live_summary.json" ]; then
    grep -E '^live: ([0-9]+ of |the VIO did not start)' "$OUT/live.log" | tail -2
    ls "$OUT"
  else
    echo "NOTE: the VIO wrote no summary. The end of its log:" >&2
    tail -5 "$OUT/live.log" >&2 || true
  fi
}
cleanup() {
  trap - EXIT INT TERM
  set +e                                    # every step below runs, whatever the one before did
  [ -n "$TAIL_PID" ] && kill "$TAIL_PID" 2>/dev/null || true
  # Cameras first, the IMU after them, the VIO last: the IMU brackets the cameras, and the
  # VIO should see the end of both before it writes its summary. Stopped by NAME -
  # `docker stop` sends the compose stop_signal (SIGINT), which is what lets the capture
  # node release its Argus sessions.
  for n in "$CAP_NAME" "$IMU_NAME"; do
    if docker ps -a --format '{{.Names}}' | grep -qx "$n"; then
      docker stop -t 25 "$n" >/dev/null 2>&1 || true
      echo "--- $n, last lines"
      docker logs "$n" 2>&1 | grep -E "vio link|samples,|WARN|ERROR|REFUSING" | tail -3 || true
      docker rm "$n" >/dev/null 2>&1 || true
    fi
  done
  if [ -n "$VIO_PID" ] && kill -0 "$VIO_PID" 2>/dev/null; then
    # TERM, not INT: a job started in the background of a script has SIGINT ignored.
    kill -TERM "$VIO_PID" 2>/dev/null || true
    wait "$VIO_PID" 2>/dev/null || true
  fi
  [ -d "$OUT" ] && summary
}
trap cleanup EXIT
trap 'exit 130' INT TERM

mkdir -p "$OUT"
echo "starting the VIO: $VIO_BIN live --listen $VIO_LINK $VIO_ARGS"
# shellcheck disable=SC2086  # VIO_ARGS is a list of arguments on purpose
( cd "$VIO_DIR" && exec "$VIO_BIN" live --listen "$VIO_LINK" --out "$OUT" $VIO_ARGS ) \
  > "$OUT/live.log" 2>&1 &
VIO_PID=$!
# The GPU lane builds its pipelines before it listens; give it a minute.
for _ in $(seq 1 120); do
  grep -q "listening on" "$OUT/live.log" 2>/dev/null && break
  kill -0 "$VIO_PID" 2>/dev/null || fail "slamrs-lc live exited at start:
$(tail -5 "$OUT/live.log")"
  sleep 0.5
done
grep -q "listening on" "$OUT/live.log" || fail "slamrs-lc live is not listening after 60 s:
$(tail -5 "$OUT/live.log")"
grep "listening on" "$OUT/live.log"

if [ "${LOG:-0}" = "1" ]; then
  [ "$SECS" -gt 0 ] || SECS=90
  echo "LOG=1: handing over to log_rig.sh for ${SECS} s - it records what the VIO is sent"
  tail -n 0 -f "$OUT/live.log" &
  TAIL_PID=$!
  MOTION_SECONDS="$SECS" LOG_LABEL="$LABEL" ./scripts/log_rig.sh
  exit 0
fi

# The gates (trigger_mode, generator, polarity), EXPOSURE_US and TRIGGER_FPS, and the
# nvargus-daemon restart - the same file log_rig.sh uses.
. scripts/rig_preflight.sh
echo "preflight OK  trigger_mode=1  active_low  ${TRIGGER_FPS} fps  exposure_us=${EXPOSURE_US}"

echo "starting the IMU first - leave the rig at rest; the VIO starts when it moves"
EXPOSURE_US="$EXPOSURE_US" IMU_RATE="${IMU_RATE:-200}" \
  docker compose run -d --name "$IMU_NAME" vioimu >/dev/null
sleep 4
docker ps --format '{{.Names}}' | grep -qx "$IMU_NAME" \
  || fail "the IMU container exited immediately. Its log:
$(docker logs "$IMU_NAME" 2>&1 | tail -20)"

# MOTION_SECONDS is cleared for the container on purpose: this script does the timing, and
# stops the capture by name, so the end does not depend on a signal reaching it.
EXPOSURE_US="$EXPOSURE_US" MOTION_SECONDS="" \
  docker compose run -d --name "$CAP_NAME" viocap >/dev/null
echo "cameras starting (about 15 s)$([ "$SECS" -gt 0 ] && echo "; running for ${SECS} s" || echo "; Ctrl-C to stop")"

tail -n 0 -f "$OUT/live.log" &
TAIL_PID=$!
T0=$SECONDS
while docker ps --format '{{.Names}}' | grep -qx "$CAP_NAME"; do
  if [ "$SECS" -gt 0 ] && [ $((SECONDS - T0)) -ge "$SECS" ]; then
    echo "MOTION_SECONDS=${SECS} elapsed - stopping"
    break
  fi
  kill -0 "$VIO_PID" 2>/dev/null || { echo "the VIO exited - stopping" >&2; break; }
  sleep 2
done
if ! docker ps --format '{{.Names}}' | grep -qx "$CAP_NAME"; then
  echo "NOTE: the capture container exited on its own - see its last lines below" >&2
fi
