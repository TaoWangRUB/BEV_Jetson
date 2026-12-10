# shellcheck shell=bash
# RIG PREFLIGHT, shared by every script that starts the cameras. SOURCED, not run:
#
#   . scripts/rig_preflight.sh     # from the repo root, on the TX2 host
#
# It refuses (exit 1) unless the rig is in the state a synchronised capture needs, restarts
# nvargus-daemon, and leaves behind:
#   EXPOSURE_US   the generator's measured pulse width, which in trigger mode IS the exposure
#   TRIGGER_FPS   the generator's rate
#   fail          print "REFUSING: ..." and exit
#   range_stream_off   stop the MCU's range stream (call it again when a run ends)
# It was the first half of log_rig.sh until vio_rig.sh needed the same gates; one copy, so
# the two cannot drift apart.

TRIG_PORT="${TRIG_PORT:-/dev/ttyTHS1}"
TRIGCTL="${TRIGCTL:-/home/nvidia/j106-trigctl.py}"
fail() { echo "REFUSING: $*" >&2; exit 1; }

# PREFLIGHT GATES RATHER THAN WARNS, because both of these reset on a POWER CYCLE and
# neither announces itself. With trigger_mode=0 the cameras free-run while the generator
# keeps pulsing happily; with the wrong polarity every image is 3-4x darker. Both were wrong
# after the 2026-09-03 battery repower, and a run that starts wrong is expensive to diagnose
# afterwards - the images look plausible either way.
# STOP THE MCU STREAMING, not just the container reading it.
#
# `range auto <div>` is a setting in the FIRMWARE: it survives the container, the script and
# a reboot of the TX2, because the MCU is separately powered. Stopping the rangelog
# container only removes the reader - the MCU carries on emitting "!range_cm=N pulses=M" at
# the trigger rate forever. Both serial ports then stay flooded, and `j106-trigctl.py` can
# no longer get a clean reply: it TIMES OUT. Since log_rig.sh gates on the generator's
# status, that means the next run REFUSES TO START, and the cause looks like a dead
# generator rather than a leftover stream. This has bitten repeatedly.
#
# Written raw rather than through trigctl on purpose: trigctl cannot be used to fix this,
# because it is itself the thing the flood breaks. A direct write gets through regardless.
range_stream_off() {
  stty -F "$TRIG_PORT" 115200 raw -echo 2>/dev/null || return 0
  printf 'range auto 0\r\n' > "$TRIG_PORT" 2>/dev/null || true
  sleep 0.3
}

# Clear a stream left behind by a PREVIOUS run before probing the generator. Without this
# the recovery only works if the last run exited cleanly - which is exactly the case where
# it was not needed. A crashed or killed run is the one that strands the stream, and then
# every subsequent run refuses on a generator that is actually fine.
range_stream_off

trig=$(cat /sys/module/imx296/parameters/trigger_mode 2>/dev/null || echo missing)
[ "$trig" = "1" ] || fail "trigger_mode=$trig, expected 1.
  echo 1 | sudo tee /sys/module/imx296/parameters/trigger_mode"

status=$(timeout 20 python3 "$TRIGCTL" --port "$TRIG_PORT" status 2>/dev/null) \
  || fail "cannot read the trigger generator on $TRIG_PORT. exposure_us would be a guess,
  and the stamp is SOF - exposure/2, so a wrong value silently biases every timestamp."
echo "$status" | grep -q "running=1" || fail "the trigger generator is not running."
echo "$status" | grep -q "polarity=active_low" || fail "polarity is not active_low.
  python3 $TRIGCTL --port $TRIG_PORT raw 'pol 0'"

PULSE_NS=$(echo "$status" | sed -n 's/^ch1_exposure_us=[0-9]* pulse_ns=\([0-9]*\).*/\1/p')
[ -n "$PULSE_NS" ] || fail "could not parse pulse_ns from the generator status"
EXPOSURE_US=$(( (PULSE_NS + 500) / 1000 ))
FPS_MILLI=$(echo "$status" | sed -n 's/^fps_milli=\([0-9]*\)$/\1/p')
[ -n "$FPS_MILLI" ] || fail "could not parse fps_milli from the generator status"
TRIGGER_FPS=$(( FPS_MILLI / 1000 ))
[ "$TRIGGER_FPS" -gt 0 ] || fail "generator reports ${TRIGGER_FPS} fps"

# A SIGKILLed or crashed run leaks its Argus CaptureSession and the NEXT run dies with
# "no session for 0" / "Argus setup failed" - which is what happened on the first two runs of
# log_rig.sh. Restarting the daemon is the documented cure and costs a second, so do it every
# time rather than only after a visible crash: the leak is invisible until the next start.
# (openspec retarget-vo-to-imx296-rig 4.6 asks for exactly this on the VO path.)
if ! sudo systemctl restart nvargus-daemon 2>/dev/null; then
  echo "NOTE: could not restart nvargus-daemon; a leaked session may fail the capture." >&2
fi
sleep 2
