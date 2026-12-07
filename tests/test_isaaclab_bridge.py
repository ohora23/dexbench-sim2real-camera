"""dexbench_sim2real_camera.isaaclab_bridge: config loading, frame timing per environment, the term, group wrapping.

Runs on a CUDA device; on the host, conftest's stub stands in for Isaac Lab.
"""
import json
from types import SimpleNamespace

import pytest
import torch
from conftest import REAL_ISAACLAB

if not torch.cuda.is_available():
    pytest.skip("SimCameraBatch runs on CUDA", allow_module_level=True)

from physicalai_sim2real_camera import CameraConfig  # noqa: E402

from dexbench_sim2real_camera import isaaclab_bridge as ib  # noqa: E402

W, H, FOVY = 64, 36, 60.0
DT = 1.0 / 30.0


def frames(n, value):
    return torch.full((n, H, W, 3), value, dtype=torch.uint8, device="cuda")


def first_px(t, i=0):
    return int(t[i, 0, 0, 0])


# ── load_camera_config, camera_model ──────────────────────────────────────────


def test_preset_switches_off_blur_and_rolling_shutter():
    with pytest.warns(UserWarning, match="switched off"):
        cfg = ib.load_camera_config("calibrated", W, H)
    assert (cfg.width, cfg.height, cfg.exposure_s, cfg.readout_s) == (W, H, 0.0, 0.0)
    assert cfg.sigma_shot > 0 and cfg.latency_s > 0  # the rest of the preset stays


def test_ideal_preset_is_identity():
    assert ib.load_camera_config("ideal", W, H) == CameraConfig(W, H)


def test_unknown_preset_is_refused():
    with pytest.raises(ValueError, match="unknown preset"):
        ib.load_camera_config("nope", W, H)


def test_json_config(tmp_path):
    path = tmp_path / "cam.json"
    path.write_text(json.dumps({"sigma_read": 0.01, "dist": [0, 0, 0, 0, 0], "latency_s": 0.05}))
    cfg = ib.load_camera_config(str(path), W, H)
    assert (cfg.width, cfg.height, cfg.sigma_read, cfg.latency_s, cfg.dist) == (W, H, 0.01, 0.05, (0, 0, 0, 0, 0))


@pytest.mark.parametrize("field", ["width", "not_a_field"])
def test_json_refuses_size_and_unknown_fields(tmp_path, field):
    path = tmp_path / "cam.json"
    path.write_text(json.dumps({field: 1}))
    with pytest.raises(ValueError, match=field):
        ib.load_camera_config(str(path), W, H)


def test_camera_model_carries_the_fov():
    model = ib.camera_model(W, H, FOVY)
    assert model.ncam == 1 and model.cam_fovy[0] == pytest.approx(FOVY)
    assert (model.vis.global_.offwidth, model.vis.global_.offheight) == (W, H)


# ── RealisticCameraStage ──────────────────────────────────────────────────────


def test_identity_config_passes_frames_through():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.0), 2, FOVY)
    img = torch.randint(0, 256, (2, H, W, 3), dtype=torch.uint8, device="cuda")
    assert torch.equal(stage(img, [0.0, 0.0]), img)


def test_noise_changes_frames_a_little():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, sigma_read=0.02, latency_s=0.0, seed=3), 1, FOVY)
    img = frames(1, 128)
    out = stage(img, [0.0])
    assert 0 < (out.float() - img.float()).abs().mean() < 20 and out.dtype == torch.uint8


def test_latency_delivers_older_frames_and_holds_them():
    # 0.1 s at 30 fps: the frame captured at step k reaches the policy at step k + 3; before that the newest
    # capture stands in (identity effects, so its value is the step's own)
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.1), 1, FOVY)
    assert [first_px(stage(frames(1, 10 * k), [k * DT])) for k in range(8)] == [0, 10, 20, 0, 10, 20, 30, 40]


def test_frames_before_the_first_delivery_already_carry_the_effects():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, sigma_read=0.02, latency_s=0.1, seed=3), 1, FOVY)
    img = frames(1, 128)
    assert not torch.equal(stage(img, [0.0]), img)


def test_full_calibrated_preset_runs_with_jitter_and_drops():
    with pytest.warns(UserWarning):
        cfg = ib.load_camera_config("calibrated", W, H)
    stage = ib.RealisticCameraStage(cfg, 3, FOVY)
    for k in range(60):
        out = stage(frames(3, 100 + k), [k * DT] * 3)
        assert out.shape == (3, H, W, 3) and out.dtype == torch.uint8


def test_flicker_gets_the_capture_time():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.0, flicker_amp=0.2, flicker_hz=100.0), 1, FOVY)
    assert not torch.equal(stage(frames(1, 128), [0.0]), stage(frames(1, 128), [0.0025 + DT]))


def test_cameras_of_one_environment_draw_independent_noise():
    cfg = CameraConfig(W, H, sigma_read=0.02, sigma_dsnu=0.01, latency_s=0.0, seed=5)
    left, right, again = (ib.RealisticCameraStage(cfg, 1, FOVY, camera_index=k) for k in (0, 1, 0))
    img = frames(1, 128)
    out_left, out_right, out_again = left(img, [0.0]), right(img, [0.0]), again(img, [0.0])
    assert torch.equal(out_left, out_again)  # deterministic per seed
    assert not torch.equal(out_left, out_right)


def test_each_episode_draws_new_drops():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.0, drop_prob=0.5), 1, FOVY)

    def episode():
        stage.reset([0])
        return [first_px(stage(frames(1, k + 1), [k * DT])) == k + 1 for k in range(24)]

    assert episode() != episode()


def test_dropped_frames_are_never_delivered():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.0, drop_prob=1.0), 1, FOVY)
    for k in range(5):
        img = frames(1, 7 * k)
        assert torch.equal(stage(img, [k * DT]), img)  # nothing captured survives: the render passes through
    assert not stage.batch.pending(0)


def test_environments_keep_their_own_clock():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.1), 2, FOVY)
    for k in range(4):
        out = stage(torch.stack([frames(1, 10 * k)[0], frames(1, 100 + k)[0]]), [k * DT, 0.0])
    assert first_px(out, 0) == 0  # env 0: its first frame arrived
    assert first_px(out, 1) == 100  # env 1 stays at t = 0: its one capture stands in


@pytest.mark.parametrize("env_ids", [[0], None])
def test_reset_restarts_the_episode_clock(env_ids):
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.0), 1, FOVY)
    for k in range(10):
        stage(frames(1, 50), [k * DT])
    stage.reset(env_ids)
    assert first_px(stage(frames(1, 200), [0.0])) == 200


def test_without_reset_a_clock_going_back_holds_the_stale_frame():
    stage = ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.0), 1, FOVY)
    for k in range(10):
        stage(frames(1, 50), [k * DT])
    assert first_px(stage(frames(1, 200), [0.0])) == 50


@pytest.mark.parametrize("field, value, why", [
    ("exposure_s", 0.008, "sub-renders"),
    ("readout_s", 0.016, "sub-renders"),
    ("aperture_m", 0.002, "depth of field"),
    ("mount_vib_rot_deg", 0.1, "mount_vib"),
    ("fx", 50.0, "intrinsics"),
])
def test_effects_that_need_the_renderer_are_refused(field, value, why):
    with pytest.raises(ValueError, match=why):
        ib.RealisticCameraStage(CameraConfig(W, H, latency_s=0.1, **{field: value}), 1, FOVY)


def test_refused_fields_lists_every_reason():
    cfg = CameraConfig(W, H, exposure_s=0.01, latency_s=0.1, aperture_m=0.002, mount_vib_trans_m=0.001, cy=10.0)
    assert len(ib.refused_fields(cfg)) == 4 and ib.refused_fields(CameraConfig(W, H)) == []


def test_distortion_is_refused():
    with pytest.raises(ValueError, match="margin render"):
        ib.RealisticCameraStage(CameraConfig(W, H, dist=(-0.3, 0.1, 0.0, 0.0, 0.0)), 1, FOVY)


# ── RealisticImage (the observation term) ─────────────────────────────────────


def fake_env(n):
    fy = (H / 2) / torch.tan(torch.deg2rad(torch.tensor(FOVY / 2)))
    K = torch.tensor([[[fy, 0, W / 2], [0, fy, H / 2], [0, 0, 1]]] * n)
    sensor = SimpleNamespace(cfg=SimpleNamespace(width=W, height=H), data=SimpleNamespace(intrinsic_matrices=K))
    return SimpleNamespace(scene=SimpleNamespace(sensors={"cam": sensor}), num_envs=n, device="cuda:0",
                           episode_length_buf=torch.zeros(n, dtype=torch.long), step_dt=DT)


def test_term_reads_the_camera_and_applies_the_effects(monkeypatch, tmp_path):
    path = tmp_path / "cam.json"
    path.write_text(json.dumps({"latency_s": 0.1}))
    calls = []

    def image(env, sensor_cfg, data_type, normalize):
        calls.append((sensor_cfg.name, data_type, normalize))
        return frames(env.num_envs, 10 * int(env.episode_length_buf[0]))

    from isaaclab.envs import mdp

    monkeypatch.setattr(mdp, "image", image)
    sensor_cfg = SimpleNamespace(name="cam")
    env = fake_env(2)
    term = ib.RealisticImage(SimpleNamespace(params={"sensor_cfg": sensor_cfg, "camera_spec": str(path),
                                                     "camera_index": 1}), env)
    assert term.stage.batch.base.fovy_r == pytest.approx(FOVY, abs=1e-3)
    assert term.stage.batch.seed_base == term.stage.cfg.seed + 2  # camera 1 of 2 environments
    seen = []
    for k in range(5):
        env.episode_length_buf[:] = k
        seen.append(first_px(term(env, sensor_cfg=sensor_cfg, normalize=True), 1))
    assert seen == [0, 10, 20, 0, 10]  # 3 steps of latency; normalize is ignored
    assert calls[0] == ("cam", "rgb", False)
    term.reset([1])
    env.episode_length_buf[:] = 0
    assert first_px(term(env, sensor_cfg=sensor_cfg), 1) == 0


@pytest.mark.skipif(not REAL_ISAACLAB, reason="Isaac Lab's term-argument check needs Isaac Lab")
def test_term_passes_isaaclabs_argument_check():
    from isaaclab.managers import ObservationTermCfg
    from isaaclab.managers.manager_base import ManagerBase

    manager = SimpleNamespace(_env=SimpleNamespace(sim=SimpleNamespace(is_playing=lambda: False)),
                              _resolve_param_value=lambda name, key, value, resolve_callable: value)

    def check(params):
        ManagerBase._resolve_common_term_cfg(manager, "rgb", ObservationTermCfg(func=ib.RealisticImage, params=params))

    group = SimpleNamespace(rgb=SimpleNamespace(params={"sensor_cfg": None, "data_type": "rgb", "normalize": False}))
    ib.wrap_camera_terms(group, "calibrated")
    check(group.rgb.params)  # what wrap_camera_terms leaves
    check({"sensor_cfg": None})  # the defaults
    with pytest.raises(ValueError, match="expects"):
        check({"sensor_cfg": None, "stray": 1})


# ── wrap_camera_terms ─────────────────────────────────────────────────────────


def camera_group(normalize=False):
    def term(data_type):
        return SimpleNamespace(func="image", params={"sensor_cfg": None, "data_type": data_type,
                                                     "normalize": normalize})
    return SimpleNamespace(left_rgb=term("rgb"), left_depth=term("depth"), right_rgb=term("rgb"),
                           concatenate_terms=False)


def test_wrap_routes_rgb_terms_only_and_numbers_them():
    group = camera_group()
    assert ib.wrap_camera_terms(group, "calibrated") == ["left_rgb", "right_rgb"]
    assert group.left_rgb.func is ib.RealisticImage and group.left_depth.func == "image"
    assert group.left_rgb.params["camera_spec"] == "calibrated" and "camera_spec" not in group.left_depth.params
    assert (group.left_rgb.params["camera_index"], group.right_rgb.params["camera_index"]) == (0, 1)


def test_wrap_refuses_normalized_images():
    with pytest.raises(ValueError, match="normalize"):
        ib.wrap_camera_terms(camera_group(normalize=True), "calibrated")
