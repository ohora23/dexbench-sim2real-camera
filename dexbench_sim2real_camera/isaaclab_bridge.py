"""Isaac Lab backend: the frames of an Isaac Lab camera as a real camera would deliver them.

``RealisticImage`` is a class-based observation term, a drop-in for an RGB ``mdp.image`` term: it reads the
camera's render (one per policy step, from Isaac Lab's RTX camera), feeds it to ``SimCameraBatch(renderer=False)``
through ``ingest`` and returns, per environment, the frame a ``CameraStream`` delivers at that environment's
episode time. ``wrap_camera_terms`` routes every RGB term of an observation group through it, so everything that
reads the group (a policy, a camera-video recorder) sees the same frames.

What runs on Isaac renders: sensor noise and fixed-pattern noise, vignetting, black level, gamma, exposure and
auto exposure / white balance, colour matrix, Bayer, mains flicker, lens dirt, and the frame timing (fps, phase,
latency, jitter, drops). Refused at build, because they need the renderer: motion blur and rolling shutter
(``exposure_s``, ``readout_s``: several sub-renders inside one exposure, where Isaac renders one frame per step),
lens distortion (a margin render wider than the camera), depth of field, mount vibration, intrinsics other than
the Isaac camera's (``fx fy cx cy``) and MJPEG. A preset that turns blur and rolling shutter on gets them off,
with a warning.

The intrinsics come from the Isaac camera (its vertical field of view, through a one-camera MJCF), so no MJCF of
the robot is needed. Nothing here is specific to Arena or DexBench (``arena`` is that hook-up).
"""

from __future__ import annotations

import dataclasses
import json
import math
import warnings
from types import SimpleNamespace

from isaaclab.managers import ManagerTermBase
from physicalai_sim2real_camera import CameraConfig

EPISODE_STRIDE = 1 << 20
"""Seed offset between a stream's episodes; ponytail: assumes fewer than 2**20 camera-environment pairs."""


def load_camera_config(spec, width, height):
    """The ``CameraConfig`` that ``spec`` names, at the camera's ``width x height``.

    Args:
        spec: A ``CameraConfig.preset`` name, or the path of a JSON object of ``CameraConfig`` fields (for instance
            the ``camera_config.json`` that ``scripts/calibrate.py`` writes; ``width`` and ``height`` come from the
            camera, not from the file).
        width: The camera's width in pixels.
        height: The camera's height in pixels.

    Returns:
        The config; a preset gets motion blur and rolling shutter off.

    Raises:
        ValueError: An unknown preset, or a JSON file with ``width``/``height`` or fields ``CameraConfig`` lacks.
    """
    if not str(spec).endswith(".json"):
        cfg = CameraConfig.preset(spec, width, height)
        if cfg.exposure_s or cfg.readout_s:
            warnings.warn(f"preset {spec!r}: motion blur and rolling shutter need sub-renders; switched off",
                          stacklevel=2)
            cfg = dataclasses.replace(cfg, exposure_s=0.0, readout_s=0.0)
        return cfg
    with open(spec, encoding="utf-8") as f:
        fields = json.load(f)
    unknown = set(fields) - ({f.name for f in dataclasses.fields(CameraConfig)} - {"width", "height"})
    if unknown:
        raise ValueError(f"{spec}: not CameraConfig fields (or set by the camera): {sorted(unknown)}")
    if "dist" in fields:
        fields["dist"] = tuple(fields["dist"])
    return CameraConfig(width, height, **fields)


def camera_model(width, height, fovy_deg):
    """A MuJoCo model with one camera ``cam`` of the given vertical field of view; nothing renders from it.

    Args:
        width: Image width in pixels (the offscreen size).
        height: Image height in pixels.
        fovy_deg: Vertical field of view in degrees.

    Returns:
        ``mujoco.MjModel``: the intrinsics source for vignetting and the principal point.
    """
    import mujoco

    return mujoco.MjModel.from_xml_string(
        f"<mujoco><visual><global offwidth='{width}' offheight='{height}'/></visual>"
        f"<worldbody><camera name='cam' fovy='{fovy_deg}'/></worldbody></mujoco>"
    )


def refused_fields(cfg):
    """The reasons ``cfg`` cannot run on Isaac renders, empty if it can (module docstring).

    Args:
        cfg: ``CameraConfig``.

    Returns:
        A list of reasons, one per refused group of fields.
    """
    checks = {
        "exposure_s / readout_s (motion blur, rolling shutter) need sub-renders": cfg.exposure_s or cfg.readout_s,
        "aperture_m (depth of field) needs depth": cfg.aperture_m,
        "mount_vib_* moves the render camera": cfg.mount_vib_rot_deg or cfg.mount_vib_trans_m,
        "fx fy cx cy: the intrinsics are the Isaac camera's": any(v is not None for v in (cfg.fx, cfg.fy, cfg.cx,
                                                                                        cfg.cy)),
    }
    return [why for why, hit in checks.items() if hit]


class RealisticCameraStage:
    """One camera's effects for ``n`` environments: renders in, the frames a real camera delivers out.

    Each environment has its own ``CameraStream`` (capture timing, restarted by ``reset``); all share one
    ``SimCameraBatch`` that post-processes the captures on the GPU. ``camera_index`` separates the seeds
    (fixed-pattern noise, noise, drops, jitter) of the cameras of one environment; every episode draws new drops
    and jitter.
    """

    def __init__(self, cfg, n, fovy_deg, device="cuda", camera_index=0):
        """Build the batch and the streams.

        Args:
            cfg: ``CameraConfig`` (output size = the camera's).
            n: Number of environments.
            fovy_deg: The camera's vertical field of view in degrees.
            device: Torch device of the renders.
            camera_index: Index of this camera among the environment's cameras (seed separation).

        Raises:
            ValueError: A config this path cannot honour (``refused_fields``, or lens distortion).
        """
        from physicalai_sim2real_camera.batch import SimCameraBatch

        bad = refused_fields(cfg)
        if bad:
            raise ValueError("not supported on Isaac renders: " + "; ".join(bad))
        self.cfg, self.n = cfg, n
        self._offset = camera_index * n
        self.batch = SimCameraBatch(camera_model(cfg.width, cfg.height, fovy_deg), "cam", cfg, n, device=device,
                                    renderer=False, seed_base=cfg.seed + self._offset)
        if (self.batch.H_r, self.batch.W_r) != (cfg.height, cfg.width):
            self.batch.close()
            raise ValueError("lens distortion needs a margin render wider than the camera: set dist to zeros")
        self._episodes = [0] * n
        self._latest = [None] * n  # newest ingested slot per environment
        self.streams = [self._stream(i) for i in range(n)]

    def _stream(self, i):
        from physicalai_sim2real_camera.timing import CameraStream

        def ingest(data, k):
            self._latest[i] = self.batch.ingest(i, data.frame, capture_t=data.time)
            return self._latest[i]

        cam_id = self._offset + i + EPISODE_STRIDE * self._episodes[i]
        return CameraStream(None, self.cfg, cam_id=cam_id, render=ingest)

    def __call__(self, images, times):
        """The frame each environment's camera delivers at its time.

        Args:
            images: ``(n, H, W, 3)`` uint8 renders of this step, on the batch device.
            times: Each environment's time in its episode, in seconds.

        Returns:
            ``(n, H, W, 3)`` uint8: the newest delivered frame, held until a newer one arrives. Before an
            environment's first delivery (the first ``latency_s`` of an episode) its newest capture stands in,
            processed but not delayed; only while every capture so far was dropped does the render pass through.
        """
        held = [s.step(SimpleNamespace(time=float(t), frame=images[i]))
                for i, (s, t) in enumerate(zip(self.streams, times))]
        if any(self.batch.pending(i) for i in range(self.n)):
            self.batch.process()
        out = images.clone()
        for i, (handle, _, _) in enumerate(held):
            # ponytail: a real camera sends nothing before its first frame; the newest processed capture stands
            # in, so no episode starts on unprocessed renders
            handle = handle if handle is not None else self._latest[i]
            if handle is not None:
                out[i] = self.batch.rgb[handle]
        return out

    def reset(self, env_ids=None):
        """Restart the timing of these environments: their episode clock starts again at 0.

        Args:
            env_ids: Environment indices, or None for all.
        """
        for i in range(self.n) if env_ids is None else env_ids:
            i = int(i)
            self._episodes[i] += 1
            self._latest[i] = None
            self.streams[i] = self._stream(i)


class RealisticImage(ManagerTermBase):
    """Observation term: ``mdp.image`` (RGB, uint8) through ``RealisticCameraStage``.

    Params: ``sensor_cfg`` (the camera), ``camera_spec`` (``load_camera_config``'s ``spec``), ``camera_index``
    (seed separation), and ``data_type``/``normalize`` as ``mdp.image`` takes them (``normalize`` must be False).
    """

    def __init__(self, cfg, env):
        """Build the stage from the camera's size and intrinsics (environment 0's).

        Args:
            cfg: The term's ``ObservationTermCfg``.
            env: The Isaac Lab environment.
        """
        super().__init__(cfg, env)
        sensor = env.scene.sensors[cfg.params["sensor_cfg"].name]
        height, width = sensor.cfg.height, sensor.cfg.width
        fy = float(sensor.data.intrinsic_matrices[0, 1, 1])
        # ponytail: environment 0's intrinsics at build; a per-episode intrinsics variation only shifts vignetting
        fovy = math.degrees(2.0 * math.atan(height / (2.0 * fy)))
        spec = cfg.params.get("camera_spec", "calibrated")
        self.stage = RealisticCameraStage(load_camera_config(spec, width, height), env.num_envs, fovy,
                                          device=str(env.device), camera_index=cfg.params.get("camera_index", 0))

    def __call__(self, env, sensor_cfg, data_type="rgb", normalize=False, camera_spec="calibrated", camera_index=0):
        """The frames the policy sees this step.

        Args:
            env: The Isaac Lab environment.
            sensor_cfg: The camera's ``SceneEntityCfg``.
            data_type: ``"rgb"``.
            normalize: Ignored (``wrap_camera_terms`` refuses a normalizing term).
            camera_spec: Read at build.
            camera_index: Read at build.

        Returns:
            ``(num_envs, H, W, 3)`` uint8.
        """
        from isaaclab.envs import mdp

        images = mdp.image(env, sensor_cfg=sensor_cfg, data_type=data_type, normalize=False)
        times = (env.episode_length_buf.float() * env.step_dt).tolist()
        return self.stage(images, times)

    def reset(self, env_ids=None):
        """Restart the frame timing of the environments that reset.

        Args:
            env_ids: Environment indices, or None for all.
        """
        self.stage.reset(env_ids)


def wrap_camera_terms(group, camera_spec):
    """Route the RGB terms of an observation group through ``RealisticImage``.

    Args:
        group: An ``ObservationGroupCfg`` (Isaac Lab Arena's ``camera_obs``, for instance); terms whose ``params``
            say ``data_type="rgb"`` are changed in place, the others are left as they are.
        camera_spec: ``load_camera_config``'s ``spec`` for every wrapped camera.

    Returns:
        The names of the wrapped terms, in order (their ``camera_index``).

    Raises:
        ValueError: An RGB term that normalizes its images (the effects work on uint8 frames).
    """
    wrapped = []
    for name, term in vars(group).items():
        params = getattr(term, "params", None)
        if not isinstance(params, dict) or params.get("data_type") != "rgb":
            continue
        if params.get("normalize"):
            raise ValueError(f"{name}: the camera effects need uint8 frames (normalize=False)")
        term.func = RealisticImage
        params.update(camera_spec=str(camera_spec), camera_index=len(wrapped))
        wrapped.append(name)
    return wrapped
