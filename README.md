# dexbench-sim2real-camera

Make the cameras of [DexBench](https://github.com/RLWRLD/DexBench) (and any Isaac Lab environment) deliver frames
the way a real camera does: sensor noise, vignetting, auto exposure, gamma, frame latency, jitter and dropped
frames. The camera model is [physicalai-sim2real-camera](https://github.com/ohora23/physicalai-sim2real-camera);
this repository connects it to Isaac Lab's observation terms and switches it on in DexBench with one environment
variable, without editing the benchmark.

```bash
DEXBENCH_SIM2REAL_CAMERA=calibrated /isaac-sim/python.sh scripts/evaluation/policy_runner.py ...
```

Unset, nothing changes.

## How it plugs in

DexBench policies read their images from the observation group `camera_obs`, which Isaac Lab Arena builds in one
place, `EmbodimentBase.get_observation_cfg`. When the variable is set, every RGB term of that group is replaced by
`RealisticImage`, a class-based observation term that takes the RTX render of the step and returns the frame a real
camera would have delivered by then:

```
Isaac Lab RTX camera ──render──▶ RealisticImage ──▶ camera_obs ──▶ policy client ──▶ your policy server
                                  │                     └────────▶ camera videos (--record_camera_video)
                                  ├─ CameraStream per environment: fps, latency, jitter, drops (reset per episode)
                                  └─ SimCameraBatch(renderer=False): noise, vignetting, AE/AWB, gamma, ... on the GPU
```

So every consumer of `camera_obs` sees the same frames: all registered policy clients (GR00T, Cosmos, RLDX, openpi,
WAM, the VLM agent), your own policy server, and the recorded camera videos. Success checks and physics never read
the cameras and are unaffected.

DexBench's evaluation scripts start child processes, so an import in one script would not reach them. The package
therefore installs a one-line `.pth` file that makes every Python process import a tiny module; it does nothing
unless `DEXBENCH_SIM2REAL_CAMERA` is set, and when it is set it only waits for Arena's `embodiment_base` to be
imported (Arena, Isaac Lab and torch are never imported early).

## Install (DexBench container)

Inside the DexBench Isaac Sim container (`python3 docker/build.py`, then the `docker run` line of DexBench's
`docker/README.md`). Isaac Sim already provides Isaac Lab, torch, MuJoCo and OpenCV, so install with `--no-deps`:
a plain install would add a second OpenCV next to Isaac Sim's `opencv-python-headless-noffmpeg`.

```bash
/isaac-sim/python.sh -m pip install --user --no-deps \
    "physicalai-sim2real-camera @ git+https://github.com/ohora23/physicalai-sim2real-camera@v0.1.1" \
    "dexbench-sim2real-camera @ git+https://github.com/ohora23/dexbench-sim2real-camera@v0.1.0"
```

`--user` installs into the container user's home; DexBench's run command mounts that home from the host, so the
install survives container restarts. No image rebuild is needed.

## Use

| `DEXBENCH_SIM2REAL_CAMERA` | Camera |
| --- | --- |
| `calibrated` | The `calibrated` preset: typical noise, vignetting, auto exposure, 66 ms latency with jitter, 2 % drops |
| `ideal` | Identity effects (a plumbing check: frames pass unchanged) |
| `/path/camera_config.json` | Any `CameraConfig` fields, for instance the file `scripts/calibrate.py` of physicalai-sim2real-camera fits from captures of your real camera |

The variable is read by every process, so it works the same for `policy_runner.py`, `run_benchmark_cell.py` and
`eval_launch` (put it in the environment of the launch). Inside the container, set it in the command itself:
DexBench's entrypoint runs commands through `sudo`, which drops variables passed with `docker run -e`.

```bash
# one episode, with camera videos of what the policy saw
DEXBENCH_SIM2REAL_CAMERA=calibrated /isaac-sim/python.sh scripts/evaluation/policy_runner.py \
    --viz none --policy_type zero_action --num_episodes 1 --record_camera_video \
    dexbench_retail_v1_environment --scene_layout fc_260821 --task retrieve_beverage_from_clutter --anchor Fridge \
    --embodiment dexbench_rby1_wuji2_joint
```

**These are not leaderboard runs.** DexBench's evaluation signature does not cover the cameras, so its scorer does not
tell such runs apart: label them yourself (for instance a separate model key or checkpoint label per camera config).

## What runs on Isaac renders

Isaac Lab renders one frame per policy step (30 Hz in DexBench), and the frame arrives without the margin a lens
distortion needs. So:

| Effect | Fields | On Isaac renders |
| --- | --- | --- |
| Sensor noise, fixed-pattern noise, black level, gamma | `sigma_*`, `black_level`, `gamma` | yes |
| Exposure, auto exposure, auto white balance, colour matrix, Bayer | `exposure_ev`, `ae_*`, `awb_tau_s`, `ccm`, `bayer` | yes |
| Vignetting, flat field, lens PSF blur, dirt and veiling glare | `vignette`, `flat_field`, `psf_sigma_px`, `dirt_*` | yes |
| Mains light flicker | `flicker_*` | yes |
| Frame rate, phase, latency, jitter, drops | `fps`, `phase_s`, `latency_s`, `jitter_*`, `drop_prob` | yes, per environment, restarted every episode |
| Motion blur, rolling shutter | `exposure_s`, `readout_s` | no: need several renders inside one exposure (a preset gets them off, with a warning) |
| Lens distortion | `dist` | no: needs a render wider than the camera |
| Depth of field, mount vibration, custom intrinsics | `aperture_m`, `mount_vib_*`, `fx fy cx cy` | no: need the renderer or are the Isaac camera's own |

A config with a "no" field is refused when the environment is built, with the reason. The intrinsics are taken from
the Isaac camera itself. Each camera of an environment draws its own noise, and every episode draws new drops and
jitter. Until an episode's first frame is delivered (its first `latency_s`), the newest processed capture stands in.

## Any Isaac Lab environment

`isaaclab_bridge` does not depend on Arena or DexBench. In a manager-based environment config:

```python
from dexbench_sim2real_camera.isaaclab_bridge import wrap_camera_terms

wrap_camera_terms(env_cfg.observations.camera_obs, "calibrated")  # RGB terms of that group; returns their names
```

or use the term directly: `ObsTerm(func=RealisticImage, params={"sensor_cfg": SceneEntityCfg("cam"),
"camera_spec": "calibrated"})`. The terms must not normalize their images (the effects work on uint8 frames).

## Status

| Check | Result |
| --- | --- |
| Unit and integration tests (host, CUDA, stubbed Isaac Lab) | see `make cov` |
| Isaac Lab's own term-argument check on `RealisticImage` (Isaac Sim container) | `make test-isaac` |
| Offline A/B on a recorded DexBench episode (Retail Task 2, `calibrated`) | brightness 164.7 → 110.6 (auto exposure), corner/centre 0.73 → 0.63 (vignetting), 2-3 frames of delay while the robot moves |
| Full DexBench episode with the variable set | pending |

Verified against DexBench `dd7630f` (Isaac Lab 17.0.2, Isaac Lab Arena `59d95cc`) on an RTX 5080 and
physicalai-sim2real-camera v0.1.1. Arena internals this relies on: the `camera_obs` group name,
`EmbodimentBase.get_observation_cfg`, and Isaac Lab's `mdp.image` / `ManagerTermBase`; the tests pin each.

## Development

```bash
uv venv -p 3.12 .venv
uv pip install -p .venv "physicalai-sim2real-camera @ git+https://github.com/ohora23/physicalai-sim2real-camera@v0.1.1" \
    torch pytest pytest-cov ruff
uv pip install -p .venv --no-deps -e .
git config core.hooksPath .githooks   # pre-push: make lint + make cov (GitHub runners have no GPU)
make test        # host: CUDA, Isaac Lab stubbed
make test-isaac  # Isaac Sim container: adds Isaac Lab's own term-argument check
```

## License

Apache-2.0, see [LICENSE](LICENSE) and [NOTICE](NOTICE). DexBench, Isaac Lab, Isaac Lab Arena and Isaac Sim keep
their own licenses.
