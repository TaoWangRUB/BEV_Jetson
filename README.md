# BEV_Jetson

OmniNxt-style omnidirectional visual perception on a **Jetson TX2 / Auvidea J106+M110**: four
hardware-triggered fisheye cameras, an IMU and a rangefinder feeding **NVIDIA cuVSLAM**, plus a
stitched 360° panorama and a ground-plane BEV.

The TX2 is stuck on **JetPack 4.4 / CUDA 10.2 / driver r440**, which only initializes up to
glibc 2.31 — so **Ubuntu 20.04 and ROS 2 Foxy** on the board. cuVSLAM ships for CUDA 11+ and
C++17; the TX2 path is a source port. Capture, live VO, and raw logging still run **on the
board**. Offline bag → VO resim runs on the **host** (x86_64 / CUDA 12.x) so large bags do not
OOM the TX2.

**Status.** VO runs end to end: four cameras → eight virtual pinholes → `cuvslam::Odometry` in
`Multicamera` mode (~11–16 Hz on replay). Intrinsics and rig extrinsics are calibrated. The VIO
is slam-rs, developed in its own repository (slamrs-vio) since 2026-12-08: on the rig it tracks
99–100 % of the 20 camera sets a second, a pose 27–35 ms after its set, so far standing on the
bench ([3.4](#34-live-vio-slam-rs)). On the same frames it ends a walk much closer to its start
than cuVSLAM:

![slam-rs + loop closure vs cuVSLAM SLAM](docs/slamrs_vs_cuvslam.png)

### Two Docker environments

| | **TX2** (`docker-compose.yml`) | **Host** (`docker-compose.host.yml`) |
|---|---|---|
| Image | `cuvslam-foxy:tx2` | `bev-host-cuvslam:latest` |
| Dockerfile | [docker/Dockerfile.cuvslam-foxy](docker/Dockerfile.cuvslam-foxy) | [docker/Dockerfile.host-cuvslam](docker/Dockerfile.host-cuvslam) |
| Arch / CUDA | aarch64, host-mounted **CUDA 10.2**, sm_62 | x86_64, host-mounted **CUDA 12.x**, sm_86 |
| `libcuvslam.so` | `third_party/cuVSLAM/build_tx2gpu/` (TX2 port patch) | `third_party/cuVSLAM/build_host/` (**no** TX2 port) |
| ROS install | `install/` | `install_host/` |
| What it runs | live capture, fused VO, `log_rig`, modular on-board | bag replay via modular VO only (`BEV_BUILD_ARGUS=OFF`) |
| Also | — | [docker/Dockerfile.host-foxy](docker/Dockerfile.host-foxy) = DDS viewer only (no CUDA / no VO) |

Do **not** mix the two trees: never apply the TX2 port patch on a host-build checkout of
`third_party/cuVSLAM`, and do not point the host `LD_LIBRARY_PATH` at `build_tx2gpu`.

---

## 1. Hardware

| part | detail |
|---|---|
| Compute | Jetson TX2 on Auvidea J106 + M110 camera carrier |
| Cameras | **4× IMX296** global shutter, 1456×1088 mono, **~192° fisheye** |
| Sync | STM32 on the M110 drives one trigger edge to all four; `t_frame = SOF − exposure/2` |
| IMU | MPU-9250 over SPI, GPIO-edge timestamped (`bev_imu`) |
| Range | single-point rangefinder (`bev_range`), for scale and floor height |
| Board software | JetPack 4.4, CUDA 10.2, sm_62, Ubuntu 20.04, ROS 2 Foxy (`cuvslam-foxy:tx2`) |
| Host software | x86_64, CUDA 12.x, Foxy in `bev-host-cuvslam` (offline resim) |

Two frames, and they are not the same one:

- **body** — FLU: x forward, y left, z up. The vehicle frame; ROS `base_link`.
- **rig** — cuVSLAM's word for its own reference frame.

The cameras sit at ±45° and ±135° in body yaw, 90° apart, and the modules are mounted **inverted**
(180° roll). The authoritative layout, including the measured IMU axes, is
[config/rig/rig_layout.yaml](config/rig/rig_layout.yaml) — calibration results are *checked against*
it, because a dropped 180° roll or a swapped axis still produces plausible-looking numbers.

## 2. Why virtual pinholes

cuVSLAM accepts four distortion models, and **omni/Mei is not one of them**. Its `Fisheye` model is
also mathematically capped below 180° FOV. Our lenses are ~192°, so neither direct route is legal.

Instead each fisheye is remapped on the GPU into **two virtual pinholes**, giving cuVSLAM eight plain
`Pinhole` cameras that tile the ring. This is the OmniNxt architecture, and it is why the pipeline
calibrates omni in the first place. The full argument — including the arctan proof of the 180°
ceiling and the frustum-overlap gate that otherwise rejects a surround rig — is in
[docs/cuvslam_tx2.md](docs/cuvslam_tx2.md).

## 3. Procedures

**Live capture / logging / fused VO** run through [docker-compose.yml](docker-compose.yml) from
the repo root **on the TX2** (`/media/nvidia/workspace/BEV_Jetson`). **Offline bag → VO** uses
[docker-compose.host.yml](docker-compose.host.yml) on the laptop. Edit on the host, push, pull on
the board.

```bash
export TX2=tx2-eth                              # or tx2-wlan
export BEVDIR=/media/nvidia/workspace/BEV_Jetson
ssh    $TX2 "cd $BEVDIR && <command>"           # non-interactive
ssh -t $TX2 "cd $BEVDIR && <command>"           # interactive (a run you watch live)

# sync host → board
git push
ssh $TX2 "cd $BEVDIR && git pull --no-recurse-submodules"
```

Script index (what each file does, and where it runs): [scripts/README.md](scripts/README.md).
Deep build / fused-vs-modular numbers: [docs/build_and_run.md](docs/build_and_run.md).

### 3.0 One-time build

**On the TX2** (live VO + logging):

```bash
# from $BEVDIR
sudo ./scripts/setup_tx2_docker.sh        # once: docker + nvidia runtime (log out/in for the group)
docker compose build                      # cuvslam-foxy:tx2 image
docker compose run --rm build-cuvslam     # libcuvslam.so (CUDA-10.2 port → build_tx2gpu/)
docker compose run --rm build-ws          # ROS 2 workspace → install/
```

`./scripts/port/build_and_validate.sh` does image → `libcuvslam.so` → `WarmUpGPU` smoke test in one
shot. Re-run `build-ws` after any C++ change; re-run `build-cuvslam` only after a cuVSLAM / patch
change.

**On the host** (offline bag → VO; needs NVIDIA Container Toolkit + a CUDA 12.x toolkit at
`/usr/local/cuda`, or set `CUDA_HOST_MOUNT`):

```bash
# from the repo root on the laptop
docker compose -f docker-compose.host.yml build
docker compose -f docker-compose.host.yml run --rm build-cuvslam-host   # → build_host/
docker compose -f docker-compose.host.yml run --rm build-ws-host        # → install_host/
```

Re-run `build-ws-host` after `bev_cuvslam` / `bev_camera` changes; re-run `build-cuvslam-host`
only after a cuVSLAM submodule bump. The host build **refuses** if the TX2 port stamp is present
under `third_party/cuVSLAM/`.


### 3.1 Run the whole pipeline (live VO)

The deployed path is the **fused** node: Argus NVMM → CUDA → cuVSLAM in one process (no DDS
images). Prefer it for measurement. The **modular** path (capture node + VO over DDS) is for
bring-up and bag replay — the fused node cannot replay a bag, by construction.

**Preflight (do this after every reboot / power cycle).** `trigger_mode` and generator polarity
reset silently; a free-running or wrong-polarity rig still produces images and then wastes a run.

```bash
# on the TX2 host — after every reboot / power cycle
echo 1 | sudo tee /sys/module/imx296/parameters/trigger_mode
# Prefer USB CDC when the last run left the rangefinder streaming on ttyTHS1
# (a leftover `range auto` stream makes trigctl on THS1 hang → log_rig REFUSING):
python3 /home/nvidia/j106-trigctl.py --port /dev/ttyACM0 raw 'fps 20'
python3 /home/nvidia/j106-trigctl.py --port /dev/ttyACM0 raw 'pol 0'
python3 /home/nvidia/j106-trigctl.py --port /dev/ttyACM0 status
# expect: running=1, polarity=active_low, fps_milli=20000, lidar_stream_div=0
# if a previous log left the stream on:  ... raw 'range auto 0'
sudo systemctl restart nvargus-daemon; sleep 2
```

**Live VO**

```bash
docker compose run --rm fused             # recommended: zero-copy VO → /cuvslam/odometry + TF
# RECORD=1 docker compose run --rm fused  # also bags odometry + TF (no images)

docker compose run --rm modular           # capture + VO over DDS (bring-up / comparison)
docker compose run --rm panorama          # /bev/panorama for rviz
docker compose run --rm shell             # interactive Foxy shell
```

Params: [ros2/bev_cuvslam/config/fused_vo_params.yaml](ros2/bev_cuvslam/config/fused_vo_params.yaml)
(`ports: [c,d,e,f]`, `exposure_us`, `ae_lock: auto`). Override with
`... bev_cuvslam_fused.launch.py params:=/abs/path.yaml`.

**Watch the log for these three.** cuVSLAM reports none of them — it has no image-quality input,
no quality field in `PoseEstimate`, and its own tracking messages only fire when the solve *fails*,
which is not what any of these are. The node checks instead:

| line | what it means |
|---|---|
| `camN is NN% saturated at/above 227` | the scene is brighter than the trigger pulse width can hold. Features die and the pose will freeze, then jump. **Shorten the pulse** (`j106-trigctl.py`), not the AE — AE is locked because under external trigger it cannot reach its actuator and hunts on gain |
| `camN has LOST TEXTURE` | **the warning that comes FIRST.** There is nothing left to track — blown highlights, a blank wall, or too little light. On run1 all four cameras collapsed to ~11-20 % of their gradient baseline for 2.6-3.5 s from t=44.5 s, and the 50 m teleport landed at t=47.4 s, *on the recovery edge*. Not one frame in that log is byte-identical to its predecessor, so nothing that looks for duplicate frames sees it: the pixels keep dithering, the content is gone. Tune with `texture_collapse_fraction` / `texture_collapse_frames` |
| `pose has not moved at all for N sets` | cuVSLAM is repeating its last estimate, not measuring |
| `pose JUMPED x m in y ms` | tracking was lost and re-initialised elsewhere; everything after is in a new frame |

**Read that table top to bottom — it is the causal order.** Texture collapse is the fault; the
frozen pose and then the jump are what it does to the tracker two to three seconds later. The
operator fix is the trigger pulse width (`j106-trigctl.py`) or the route, never the AE.

A negative covariance diagonal is reported too — that is a rank-deficient solve, not a large
uncertainty, and it is the only quality signal cuVSLAM actually exposes.

**The TF tree is `map -> odom -> cam1_optical_frame`, and the two edges mean different things.**
REP-105 requires `odom -> base` to be continuous, so a tracking re-init may not go out on it: the
node folds each discontinuity into a correction and publishes it on `map -> odom`, where a jump is
legal. Measured on `run1_motion` (11 discontinuities): `odom -> cam1_optical_frame` max step
**0.21 m / 4.2 m/s**, `map -> odom` max step **50.37 m**, and `/cuvslam/odometry` keeps the raw
50.53 m teleport because it is the measurement record §5 is computed from. **So `/cuvslam/odometry`
and the `odom` TF deliberately disagree after the first jump** — the topic is the tracker's global
estimate, the odom edge is the continuous local frame. `tf_absorb_jumps:=false` restores the old
single-edge behaviour; `max_speed_mps` (default 5) is the threshold. Tune the gate with
`saturation_level` / `saturation_warn_fraction`; `cuvslam_verbosity` and `cuvslam_debug_dump_dir`
turn on the library's own logging and its edex dump of every `Track()` call.

**Measured motion test (tape + odometry)** — gates on trigger_mode / polarity / pulse width,
restarts Argus, writes a run directory under `/media/nvidia/workspace/motion_<label>_…`:

```bash
# on the TX2, from $BEVDIR
./scripts/vo/run_motion_test.sh walk1 5.0                 # fused VO, bag odom+tf; tape = 5.0 m
MOTION_SECONDS=60 ./scripts/vo/run_motion_test.sh walk1 5.0   # auto-stop after 60 s
./scripts/vo/run_motion_test.sh walk1 5.0 --record-images     # modular + camera bag (replayable)
# then on the host:
python3 scripts/vo/analyze_motion.py /path/to/motion_walk1_…
```

Do **two passes** if you want both live numbers and a replayable image bag: `--record-images`
competes for CPU/I/O and is a different pipeline. Stop with `Ctrl-C` / `docker stop`, never
`docker rm -f` — a SIGKILL leaks the Argus session.

**Quick visual check that cameras are alive**

```bash
./scripts/capture_montage_tx2.sh /tmp/bev.png    # 4-up still off the board
# or live preview (host + board): scripts/stream/csi_sender.sh + csi_receiver.sh
```

**When a camera goes black** (`acquireFrame timeout`, dark montage tile) — least to most invasive:

```bash
# 1. Argus wedged (usual after SIGKILL)
ssh $TX2 "docker ps -aq --filter ancestor=cuvslam-foxy:tx2 | xargs -r docker rm -f; echo nvidia | sudo -S systemctl restart nvargus-daemon"

# 2. One cam binds but won't stream — shared reset from a bound sibling
ssh $TX2 "echo 1 | sudo tee /sys/bus/i2c/devices/2-0010/j106_reset_recover; echo nvidia | sudo -S systemctl restart nvargus-daemon"

# 3. Still dead → cold power-cycle (pull the DC barrel ~10 s; soft reboot leaves rails up)
```

If i2c shows `UU` but frames never arrive after all three, it is a CSI ribbon fault.

---

### 3.2 Log data (raw cameras + IMU + range)

**Do not bag images on the board.** `ros2 bag record` tops out at ~6–7 fps (writer-bound). Log
**raw** at the trigger rate, then convert offline.

The one command for a full rig recording (cameras + IMU + range into one directory) is
[scripts/log_rig.sh](scripts/log_rig.sh). It runs on the **TX2 host**, gates on trigger_mode /
polarity / generator rate, restarts `nvargus-daemon`, and brackets the cameras with the IMU.

```bash
# on the TX2, from $BEVDIR — prefer 20 fps (see rates below)
python3 /home/nvidia/j106-trigctl.py --port /dev/ttyTHS1 fps 20

MOTION_SECONDS=60 LOG_LABEL=run1 ./scripts/log_rig.sh
# → /home/nvidia/logs/imglog_run1_<stamp>/
#    cam{1..4}.raw          concatenated mono8 (1456×1088)
#    cam{1..4}_index.csv    stamp_ns, byte_offset
#    cam{1..4}.csv          every trigger edge (seq, capture_id, sof, exposure, image=0|1)
#    geometry.txt           width / height / bytes_per_frame
#    imu0.csv               CLOCK_MONOTONIC, brackets the cameras (~200 Hz)
#    range0.csv             one reading per trigger edge by default (RANGE_DIV=1 → 20 Hz
#                           at the preferred fps); join on pulses, not stamp (±1 frame)

# override range rate only if you must (higher than 1 is slower; 1 is the firmware max)
# RANGE_DIV=2 MOTION_SECONDS=60 LOG_LABEL=run1 ./scripts/log_rig.sh
```

**Rates (measured on this board)**

| config | bandwidth | result |
|---|---|---|
| **20 fps, all four on eMMC** (`LOG_DIR=/logs`) | ~127 MB/s | **lossless** interior sets; practical max ~90 s of free eMMC |
| 30 fps, split `LOG_DIRS=/logs,/logs,/sdlog,/ramlog` | ~190 MB/s split | ~97 % complete sets; degrades over the run |
| 30 fps, all four on `/logs` | 190 MB/s vs 136 | **refused** by the bandwidth gate (would drop frames) |

```bash
# 20 fps, single target (default / recommended)
MOTION_SECONDS=60 LOG_LABEL=run1 ./scripts/log_rig.sh

# 30 fps only if you need it — must split, and accept residual loss
python3 /home/nvidia/j106-trigctl.py --port /dev/ttyTHS1 fps 30
LOG_DIRS="/logs,/logs,/sdlog,/ramlog" MOTION_SECONDS=60 LOG_LABEL=run30 ./scripts/log_rig.sh
```

Images alone (no IMU): `EXPOSURE_US=4986 TRIGGER_FPS=20 LOG_DIR=/logs MOTION_SECONDS=60 docker compose run --rm logonly`
— but prefer `log_rig.sh`; it owns the preflight. Cameras-only detail and the bandwidth /
warmup rules live in the header of [scripts/log_raw.sh](scripts/log_raw.sh).

**Space.** eMMC is tight (~16 GB free typical). Delete or copy off finished logs before the next
long run. Quote **motion duration**, not wall-clock recording length — stop when the motion
stops (see §3.3).

**Pull a log to the host**

```bash
scp -r $TX2:/home/nvidia/logs/imglog_run1_<stamp> datasets/
```

---

### 3.3 Analyse logged data

All of these run on the **host** (or anywhere with the repo + python deps), against a raw log
directory. Completeness and usefulness are separate: a stationary rig produces a flawless log
with nothing in it for VO.

**1. Is the log intact? Was the rig moving?**

```bash
python3 scripts/port/check_log_sets.py datasets/imglog_run1_<stamp>
```

Reports complete 4-camera sets, **interior** completeness (excludes the ragged start/stop edge),
the **motion window** from `imu0.csv`, and — when present — **IMU rate / seq gaps / camera
bracket** plus **rangefinder rate / pulse-step misses / divisor**. Look for
`INTERIOR sets: … <- LOSSLESS`, `frames DURING motion`, and range `missed pulse steps: 0`.

**2. Where did a missing edge go?** (sensor missed it vs capture loop too slow)

```bash
python3 scripts/port/locate_frame_loss.py datasets/imglog_run1_<stamp>
# optional: --period-us 50000   # 20 fps; default = median inter-frame gap
```

**3. Convert raw → rosbag2 (Foxy v4), then replay VO on the host**

```bash
# on the host — convert only the moving part (same motion_window() as check_log_sets)
python3 scripts/port/raw_log_to_bag.py datasets/imglog_run1_<stamp> \
  -o /tmp/run1.bag --motion
# optional: --pad-s 1.0   # keep ±1 s of stillness so VO can initialise
# optional: --compress    # zstd the .db3
# avoid --max-frames N alone: it takes the FIRST N frames (often the stationary lead-in)

# preferred: modular VO on the laptop (avoids TX2 OOM on ~60 s / multi-GB bags)
./scripts/vo/replay_host.sh /tmp/run1.bag 0.5
# → datasets/replay_out/odom_<stamp>/   (/cuvslam/odometry + /tf)
# RATE=0.25 for slower play / fewer set drops; default rate is 0.5

# for the Rerun viewer below, which needs the tracked features:
OBS=1 ./scripts/vo/replay_host.sh /tmp/run1.bag 0.25
# → datasets/replay_out/obs_<stamp>/    (+ /cuvslam/landmarks + /cuvslam/observations)
# the landmark export runs on the Track() thread, so keep OBS off for any run whose
# RATE or trajectory is the measurement
```

**Loop closure on a logged run** — `SLAM=1` builds `cuvslam::Slam` on top of the same tracker and
publishes the corrected pose and the optimised trajectory **beside** the pure-VO ones, never in
place of them (`/cuvslam/odometry` stays pure VO so the §5 figures remain comparable):

```bash
SLAM=1 ./scripts/vo/replay_host.sh /tmp/run1.bag 0.4
# → + /cuvslam/slam_odometry  corrected pose, per frame
#   + /cuvslam/slam_path      the WHOLE optimised trajectory, re-read each time (a closure
#                             re-optimises the graph, so accumulating slam_odometry is wrong)
#   + /cuvslam/loop_closures  where each loop closed, one stamp per pose
#   + /cuvslam/loop_closure_edges
# SLAM_MAX_MAP_SIZE=300 restores the real-time pose-graph cap; the script defaults to 0
# (unlimited) offline, because 300 ended the optimised path at t=41.6 s of a 57 s run
```

`Slam::Track()` consumes `Odometry::State`, not images — so enabling it turns the observation and
landmark exports on **inside** the Odometry config and the cost lands in `Track()`: 9–12 ms without,
**16–33 ms with, spiking to 133 ms**. At 1.0× the budget is 50 ms/set, so it overruns, drops sets,
and the widened gaps make the **tracker** fail — a 3.42 m step appears that is simply absent from a
clean run. Hence the 0.4× default and the warning above 0.6×; at 0.4× the VO returns to baseline
exactly (859 vs 861 poses, 22.21 vs 22.24 m). **Offline only** — the TX2 cannot slow time, and its
50–90 ms `Track()` against a 50 ms budget means the degraded trajectory *is* the real-time result
there.

Whether loop closure actually helps is **still open, and this log cannot answer it**: the 63
"revisits" are a median 2.45 s apart (the tracker rematching somewhere it saw seconds ago, with no
drift accumulated), the graph's edges *are* the odometry deltas so SLAM can only redistribute VO's
error, and the SLAM-vs-VO difference (0.70 m median) is under the pipeline's own replay-to-replay
noise floor (1.13 m). Answering it needs a closed circuit returned to the start, with
`tape_metres.txt` — see `openspec/changes/add-replay-visual-diagnostics` 1.7.

Foxy’s `ros2 bag play` on this stack has **no `--clock`**; VO matches on image header stamps.
A few percent of sets can show 50 ms skew during playback (bag topics delivered out of lock-step) —
that is a **replay** artifact, not missing frames in the raw log. Prefer `check_log_sets` for
logging health.

**This was fixed, and the table below is the pre-fix record.** `replay_host.sh` now defaults to
`IMAGE_QOS=reliable` at depth 100; measured on `run1_motion` at 0.5x on 2026-09-07, that gives
**0 skew-gate drops** and 1135-1146 poses from 1155 sets (98-99 %), against the 81-84 % below.
Set `IMAGE_QOS=sensor_data` to reproduce the old behaviour.

The cause was **transport, not compute, and slowing the replay did not fix it.** Measured on
`run1_motion`, whose own header stamps are max 1 µs skew with zero sets over 1 ms — so the
conversion was not at fault:

| replay rate | sets reaching the matcher | skew-gate drops | poses |
|---|---|---|---|
| 0.25× | 961 / 1155 (83 %) | 31 | 933 |
| 0.5× | 937 / 1155 (81 %) | 48 | 907 |
| 1.0× | 967 / 1155 (84 %) | 36 | 961 |

About a sixth of the sets never arrived at **any** rate. The node is nowhere near saturated on the
host — `Track()` is 6.5–10 ms and the remap ~5 ms, so ~15 ms/set, about 65 Hz — and at 1.0× it
sustained 16.7 Hz, i.e. every set that reached it. The loss is `SensorDataQoS()` being
**best-effort** over four 1.5 MB image streams: DDS discards fragments silently, the orphaned
frames pair across trigger edges, and the set fails the 1 ms gate at exactly one frame period
(50 ms at 20 Hz). The fix was reliable QoS and larger DDS buffers, not a slower replay — now the default.

TX2-side bag replay still works for short clips (`docker compose run --rm shell` + modular launch +
`ros2 bag play -r 0.5`), but a full ~7 GB motion bag has been OOM-killed on the board.

**4. Visual diagnostics (Rerun)** — eight virtual pinholes with the tracked features, trajectory,
landmarks, optional panorama / BEV. Needs an **`obs_*`** bag (step 3 with `OBS=1`) **and** the camera
bag. `rerun-sdk` will not install into the system python here (PEP 668), so it lives in a venv:

```bash
python3 -m venv --system-site-packages .venv     # once; needs python3.12-venv
.venv/bin/pip install rerun-sdk

.venv/bin/python scripts/vo/rerun_multicam.py datasets/replay_out/obs_<stamp> \
  --images /tmp/run1.bag --t-range 40:52 --frames 300 \
  --panorama --bev-fit-plane --save /tmp/run1.rrd
```

`--t-range START:END` picks a window and `--frames` then subsamples **that**; without it `--frames`
subsamples the whole run, which on a 57 s log is one pose in five — enough to step straight over a
0.75 s tracking freeze. `--save` writes an `.rrd` (`.venv/bin/rerun file.rrd`), `--spawn` opens the
desktop viewer, `--serve` serves it. Budget ~0.3 MB/frame, or ~1.2 s and ~0.45 MB per frame with
`--panorama --bev-fit-plane --fisheye` all on. **A full run renders full-featured now** — run6's
1484 frames with `--panorama --bev-fit-plane` takes ~6 min, 480 MB, peaking at 20 GB of 31.
The old advice to chunk with `--t-range` was working around a leak, not a budget: `--bev-fit-plane`
refits the plane every frame and the remap cache keyed on (height, normal) was unbounded, ~10 MB
an entry, which is what killed the 965-frame render. Bounded to `--bev-cache-size` (24) since
2026-09-08. `--t-range` is still the right tool for looking at a window, just no longer mandatory.

For just the 360° stitch, skip Rerun entirely — [scripts/vo/make_panorama.py](scripts/vo/make_panorama.py)
writes PNGs or an mp4 straight from a raw log or a camera bag:

```bash
.venv/bin/python scripts/vo/make_panorama.py datasets/imglog_run1_<stamp> --at 30 47 -o /tmp/pano
```

**5. Scale / drift verdict** (from a `run_motion_test.sh` directory that has `tape_metres.txt`)

```bash
python3 scripts/vo/analyze_motion.py /path/to/motion_walk1_…
# 5.1: tape > 0 → true-scale pass/fail (±5 %)
# 5.2: tape = 0 → return-to-origin drift over path length
```

`tape_metres.txt` is optional — without it you still get rate and continuity. **Continuity is
checked first and a discontinuous run suppresses the verdict** rather than being averaged into it:
a step implying more than `--max-speed` (5 m/s) is a tracking failure, not motion, and summing over
one gives a number that means nothing. The first second is excluded and named as cuVSLAM's
initialisation transient.

**6. Live capture health** (while a node is publishing images — modular / capture, not fused)

```bash
# inside docker compose run --rm shell, with capture already up
python3 scripts/port/luma_stability.py --seconds 30   # AE hunting → large luma p2p
python3 scripts/port/sync_check.py                    # inter-camera timestamp spread
python3 scripts/port/topic_rate.py /cam1/image_raw
```

**Typical offline chain**

```text
log_rig.sh (TX2)
  → scp/rsync to datasets/
  → check_log_sets.py
  → raw_log_to_bag.py --motion
  → replay_host.sh          # host cuVSLAM      (SLAM=1 ... 0.4  for loop closure)
  → analyze_motion.py / rerun_multicam.py
```

### 3.4 Live VIO (slam-rs)

The four cameras and the IMU into slam-rs as they are captured, a pose out for every set it
tracks. The VIO is `slamrs-lc live` from the **slamrs-vio** repository - the slam-rs work
moved there on 2026-12-08 - a host binary, put on the board by that repository's
`scripts/deploy_tx2.sh`. The capture node and the IMU node send it frames and samples over a
socket (their `vio_link` parameter), not over DDS.

```bash
# on the TX2, from $BEVDIR, the rig at rest
MOTION_SECONDS=60 ./scripts/vio_rig.sh                          # poses under $SLAMRS_VIO_DIR/out/
LOG=1 MOTION_SECONDS=60 LOG_LABEL=walk1 ./scripts/vio_rig.sh    # and the raw log of the same run
```

While the rig lies still the VIO waits, and starts when the rig is moved; from a rig that is
already moving it does not start. So far it has run on the bench only: 20 sets/s in and
tracked, a pose 27-35 ms (median) after its set. Nobody has carried the rig with it yet. The
start, the options and where the output goes are in the header of
[scripts/vio_rig.sh](scripts/vio_rig.sh).

## 4. Calibration

| stage | output | how |
|---|---|---|
| Intrinsics | `config/calib/imx296_1456x1088/camN.yaml` (omni/Mei + radtan) | tartancalib / quarterKalibr on recorded bags |
| Virtual stereo | `config/rig/virtual_stereo_imx296.yaml` | `scripts/calib/gen_virtual_stereo.py` |
| Extrinsics | `config/rig/rig_extrinsics_imx296.yaml` | `scripts/calib/pair_extrinsics.py` + `close_rig_ring.py` |
| Ground plane | `config/rig/ground_plane.yaml` | fitted from landmarks near the pose |

Procedure and how to read the results: **[docs/extrinsic_calibration.md](docs/extrinsic_calibration.md)**.
The end-to-end capture→solve walkthrough is
[scripts/calib/calibration_pipeline.ipynb](scripts/calib/calibration_pipeline.ipynb).

`extrinsic_calib.py`, `pano_tuner.py`, `scale_calib.py` and `fold_roll_for_vo.py` are IMX219-lineage
(equidistant intrinsics, `board_center` rig format) and now exit on startup — their inputs no longer
exist. Porting them means teaching them the Mei projection; `mei_project()` in
[bev_panorama_node.cpp](ros2/bev_cuvslam/src/bev_panorama_node.cpp) is the reference.

## 5. Repo layout

| path | what |
|---|---|
| [ros2/bev_camera](ros2/bev_camera) | Argus capture node — trigger-synced frames plus `FrameMeta` |
| [ros2/bev_cuvslam](ros2/bev_cuvslam) | VO nodes (fused + modular), virtual-pinhole and panorama CUDA kernels |
| [ros2/bev_imu](ros2/bev_imu) | MPU-9250 SPI reader with GPIO-edge timestamps |
| [ros2/bev_range](ros2/bev_range) | rangefinder node |
| [config/calib](config/calib) | camera intrinsics, with dated archives |
| [config/rig](config/rig) | rig layout, extrinsics, virtual stereo, ground plane |
| [docker](docker) | TX2 Foxy/CUDA-10.2 image, host cuVSLAM image, DDS-only `host-foxy` |
| [docker-compose.yml](docker-compose.yml) | TX2 services (fused, log_rig, build-…) |
| [docker-compose.host.yml](docker-compose.host.yml) | host build + bag-replay services |
| [patch](patch) | the cuVSLAM and cuNLS CUDA-10.2 port patches (TX2 only) |
| [scripts](scripts/README.md) | build, capture, calibration, replay and analysis tools — see the index |
| [openspec](openspec) | change proposals, designs and task logs |
| [third_party](third_party) | cuVSLAM, OKVIS2, OpenMAVIS submodules |

## 6. SLAM backend cost — do we hit cuVSLAM #77?

**Yes, partly, and not where it is usually looked for.** Measured on this rig
(`slam_backend_sync_rate0.2`, full 88.6 s log, 1772 sets, 512 keyframes) against cuVSLAM
[#77](https://github.com/nvidia-isaac/cuVSLAM/issues/77) and
[#136](https://github.com/nvidia-isaac/cuVSLAM/issues/136).

**The frontend is fine. The backend is what grows.** `Odometry::Track()` — PnP every frame,
triangulation and SBA on keyframes — is flat against a 10x growth in the map. `Slam::Track()`
— loop-closure matching and pose-graph optimisation — is not. Keyframes only, scene held
constant (`frame_landmarks > 300`):

| landmarks in map | backend | frontend |
|---|---|---|
| 10–20k | 90 ms | 59 ms |
| 20–30k | 166 ms | 16 ms |
| 40–50k | 200 ms | 20 ms |
| 50–60k | **255 ms** | 20 ms |

`cost ~ N^0.72`. On the same data `O(N)` predicts 336 ms and `O(log N)` predicts 102 ms —
so it sits much closer to linear than logarithmic, which is #77's complaint.

**Whether that is a fault depends on the budget, and the budget is the KEYFRAME period, not
the frame period.** This log yields 5.78 keyframes/s, so 20 fps allows **173 ms per
keyframe**. The backend runs at 62% of that in the first third, 95% in the middle, and
**153% in the last** — it crosses partway through. Past that point a keyframe costs more
than the interval that produces one, and because the SLAM queue is *unbounded and
non-blocking* (`thread_safe_queue.h`), the overrun never appears as latency. It appears as
**lost work**: loop closures fell 21 → 11 at 1.0x against 0.4x.

**#136 (staged landmarks never promoted) does NOT occur here.** The promoted map
(`DataLayer::Map`) reaches 62,865 landmarks and grows smoothly from the first seconds; no
mass staging flush, and crossing the 60 s staging lifetime produces no step. Our ring closes
the frustum union horizontally, but the ±45° carves leave it open vertically and that is
enough to drain staging normally.

### Why it still happens when the fixes are already in

Our build (`69e2f29`, post-17.0.0) **already contains every relevant upstream fix** —
`b075bd6` BFS-subgraph PGO, `095e8af` PGO solver speedup, `354c135` / `175f91a` near-plane
guards on the LSI-grid and frustum-graph tests. Nothing newer on `main` touches this.

They are not enough because they fix the **pose-graph solve**, and the growth that remains is
on the **map-query side** — loop-closure candidate matching against an ever-larger landmark
map. The only thing upstream shipped for the async case is
`Slam::Config::delay_warning_queue_size`, which *warns* that SLAM is falling behind. That is
diagnostics, not a fix, and it is off unless `cuvslam_verbosity >= 2`.

### What to do about it

**Give SLAM half the cameras.** `Slam(rig, primary_cameras, cfg)` is a *separate* argument
from `MulticameraMode` and has no validation against it: it gates which images the backend
receives (`cuvslam2.cpp:1045-1049`), so it cuts descriptor sets matched per keyframe
**without touching odometry** — `multicam_mode` stays `Precision` and the VO figures stay
comparable.

**No viewing direction is lost.** The 8 pinholes are not 8 directions: they are **4 stereo
pairs**, and the two axes in each pair sit only 1.0–2.4° apart
([config/rig/virtual_stereo_imx296.yaml](config/rig/virtual_stereo_imx296.yaml)):

| direction | pair | in `[0,2,4,6]` |
|---|---|---|
| front | vcam2 + vcam1 | vcam2 |
| left | vcam0 + vcam5 | vcam0 |
| right | vcam6 + vcam3 | vcam6 |
| rear | vcam4 + vcam7 | vcam4 |

So `[0,2,4,6]` keeps one view from **every** direction and drops only the near-co-aligned
partner. Angular coverage is unchanged (4 × 70° with the same 20° gaps between directions,
in both configurations) — what goes is the stereo redundancy inside each pair, which at
1–2° of parallax adds almost no new viewpoint for descriptor matching. That is why halving
the input cost ~30% and lost nothing.

Every config below was run twice where the result mattered, because two *identical* 20 fps
runs gave 11 and 9 closures — treat ~±20% as noise:

| config @20 fps | sets of 1774 | closures | verdict |
|---|---|---|---|
| baseline | 1721 / 1667 | 11 / 9 | over budget in the last third |
| `slam_max_map_size:=300` | — | — | **no effect on cost** — caps poses, not landmarks |
| `slam_max_landmarks_distance:=15` | 1680 | 8 | inside the noise; map did not shrink |
| `slam_throttling_ms:=1000` | **1773** | 4 | keeps frames, **starves closures** |
| **`slam_primary_cameras:=[0,2,4,6]`** | 1688 / 1602 | **19 / 15** | **~1.7x the closures** |

Four primaries is the only knob that made the backend cheaper *and* did more useful work —
backend median 167.5 → 128.9 ms, last third 264.7 → 189.2 ms, and closures 15–19 against a
9–11 baseline whose band it does not overlap. Throttling did the opposite: it kept the
frontend fed (1773 of 1774 sets) by cutting closures to 4.

```bash
# recommended at 20 fps: cheaper backend, more closures, VO untouched
SLAM=1 SLAM_PRIMARIES='[0,2,4,6]' ./scripts/vo/replay_host.sh <bag> 1.0

# if dropped frames matter more than closures, throttle instead
SLAM=1 SLAM_THROTTLING_MS=1000 ./scripts/vo/replay_host.sh <bag> 1.0

# offline analysis: full closure rate, SLAM slower than the camera
SLAM=1 ./scripts/vo/replay_host.sh <bag> 0.4

# to MEASURE the backend at all it must be inline — otherwise you time the enqueue
SLAM=1 SLAM_SYNC=1 ./scripts/vo/replay_host.sh <bag> 0.2
python3 scripts/vo/slam_cost_and_map.py --timing datasets/replay_out/<run>_timing.csv --out fig.png
```

It reduces cost without fixing the scaling — `N^0.72` is still `N^0.72`, the constant is
smaller. A long enough run will still cross the budget. Full workings in
[openspec/changes/add-replay-visual-diagnostics/tasks.md](openspec/changes/add-replay-visual-diagnostics/tasks.md) §1.7l–1.7p.

### The odometry side: `multicam_mode`

The frontend has its own knob, and it is the one for the TX2. `MulticameraMode::Precision`
makes all 8 virtual cameras primary — each gets its own mono tracker — and `Track()` on the
TX2 measured **87.6 ms** against 50 ms per set at 20 fps. `performance` (or `moderate`, which
is identical on four disjoint pairs) keeps one primary per stereo pair, `{0,1,2,5}` per
`scripts/vo/verify_fig_primaries.sh`: every direction is still tracked, the partner lends
stereo depth.

Host, VO only, 1.0x, nothing else on the GPU, each config run twice:

| | `Track()` mean | p95 | jumps | vs Precision (RMS) |
|---|---|---|---|---|
| run6 precision | 15.9 / 16.6 ms | 22.8 / 25.6 ms | 0 / 0 | noise floor 0.41 m |
| run6 performance | **9.2 / 8.9 ms** | 15.3 / 14.5 ms | 0 / 0 | 0.50 / 0.43 m |
| run5 precision | 21.4 / 20.5 ms | 27.6 / 26.3 ms | 0 / 0 | noise floor 0.06 m |
| run5 performance | **12.4 / 12.2 ms** | 16.2 / 15.8 ms | 0 / 0 | 0.17 / 0.27 m |

About **43 % off `Track()`**, trajectory within replay noise, scale unchanged. Scaled naively
that puts the TX2 near 50 ms — at the budget, not under it; measure there before relying on it.
Host timings move ~2x with GPU clock state (a Rerun viewer on the same laptop GPU made them
*faster*), so compare only runs made back to back.

**With SLAM, match the SLAM cameras to the odometry primaries.** In performance mode cameras
4 and 6 are no longer tracked, so `SLAM_PRIMARIES='[0,2,4,6]'` hands the backend two cameras
with no features: run5 fell from 21 closures to 3. `[0,1,2,5]` restores them (14 on both runs)
and neither run jumped. SLAM still overruns the 0.4x budget at keyframes in every config
(callback p95 340–500 ms):

| SLAM=1, 0.4x | run6 sets / closures / jumps | run5 sets / closures / jumps |
|---|---|---|
| precision, `[0,2,4,6]` | 1367 / 12 / 0 | 1410 / 21 / **1** |
| performance, `[0,2,4,6]` | 1411 / 13 / 0 | 1454 / **3** / 0 |
| performance, `[0,1,2,5]` | 1334 / 14 / 0 | 1275 / 14 / 0 |

```bash
MULTICAM_MODE=performance TIMING=1 ./scripts/vo/replay_host.sh <bag> 1.0            # VO only
MULTICAM_MODE=performance SLAM=1 SLAM_PRIMARIES='[0,1,2,5]' ./scripts/vo/replay_host.sh <bag> 0.4
python3 scripts/vo/compare_modes.py <ref replay dir> <other replay dir> ...           # cost + shape A/B
```

`multicam_mode` is a parameter of both nodes (`fused_vo_params.yaml` for the TX2); the default
stays `precision`, which every earlier figure in this README was measured with.

## 7. Docs

| doc | covers |
|---|---|
| [README §3](README.md#3-procedures) | **how to run, log, and analyse** — start here for commands |
| [docs/build_and_run.md](docs/build_and_run.md) | full build and run guide, recording modes, benchmarks |
| [docs/cuvslam_tx2.md](docs/cuvslam_tx2.md) | the CUDA-10.2 port, and which camera models cuVSLAM can consume |
| [docker-compose.host.yml](docker-compose.host.yml) | host offline VO build/replay (see §3.0 / §3.3) |
| [docs/timestamps.md](docs/timestamps.md) | the camera/IMU timestamp contract — the four rules |
| [docs/extrinsic_calibration.md](docs/extrinsic_calibration.md) | rig extrinsics procedure |
| [scripts/README.md](scripts/README.md) | index of every script, and where it runs |
| [README §6](README.md#6-slam-backend-cost--do-we-hit-cuvslam-77) | SLAM backend cost vs map size, and which knobs move it |

## 8. Roadmap

- [x] Port cuVSLAM to CUDA 10.2 / C++14, running on the TX2 GPU
- [x] Host offline VO (`bev-host-cuvslam` + `replay_host.sh`) for bag resim without TX2 OOM
- [x] Argus capture with a hardware trigger and one clock for camera + IMU
- [x] Calibrate the IMX296 rig: intrinsics, virtual stereo, extrinsics
- [x] VO end to end — 8 virtual pinholes, `Multicamera` mode
- [x] Replay diagnostics in Rerun: pinholes, trajectory, BEV, 360° panorama
- [ ] Resolve absolute scale (suspected ~15–20% underestimate; it enters only via extrinsic translations)
- [ ] Fuse the IMU into the VO
- [ ] Port the nearest-axis panorama seam into `bev_panorama_node`
- [ ] Ground-plane BEV stitch on the board
