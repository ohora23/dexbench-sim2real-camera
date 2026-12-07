"""dexbench_sim2real_camera.arena: patching Arena's EmbodimentBase, the post-import hook, the .pth autoload.

A throwaway ``isaaclab_arena`` package (one ``EmbodimentBase`` with a ``camera_obs`` group) stands in for Arena, so
the real import machinery runs: the hook has to catch the module as it is imported.
"""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from dexbench_sim2real_camera import arena
from dexbench_sim2real_camera.isaaclab_bridge import RealisticImage

ROOT = Path(__file__).resolve().parents[1]
EMBODIMENT_BASE = '''
from types import SimpleNamespace


class EmbodimentBase:
    enable_cameras = True

    def get_observation_cfg(self):
        cfg = SimpleNamespace(policy=SimpleNamespace())
        if self.enable_cameras:  # as Arena: no camera_obs group without cameras
            rgb = SimpleNamespace(func="image", params={"sensor_cfg": None, "data_type": "rgb", "normalize": False})
            cfg.camera_obs = SimpleNamespace(left_rgb=rgb)
        return cfg


class NoCameras(EmbodimentBase):
    enable_cameras = False
'''


@pytest.fixture
def fake_arena(tmp_path, monkeypatch):
    pkg = tmp_path / "isaaclab_arena" / "embodiments"
    pkg.mkdir(parents=True)
    (tmp_path / "isaaclab_arena" / "__init__.py").write_text("")
    (pkg / "__init__.py").write_text("")
    (pkg / "embodiment_base.py").write_text(EMBODIMENT_BASE)
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delenv(arena.ENV_VAR, raising=False)
    yield tmp_path
    for name in [m for m in sys.modules if m.split(".")[0] == "isaaclab_arena"]:
        del sys.modules[name]
    sys.meta_path[:] = [f for f in sys.meta_path if not isinstance(f, arena._PatchOnImport)]


def import_base():
    import isaaclab_arena.embodiments.embodiment_base as base

    return base


def test_no_spec_installs_nothing(fake_arena):
    assert arena.install() is False
    assert not any(isinstance(f, arena._PatchOnImport) for f in sys.meta_path)


def test_patch_wraps_rgb_terms_once(fake_arena):
    base = import_base()
    assert arena.patch_embodiment_base(base, "calibrated") is True
    assert arena.patch_embodiment_base(base, "calibrated") is False  # idempotent
    cfg = base.EmbodimentBase().get_observation_cfg()
    assert cfg.camera_obs.left_rgb.func is RealisticImage
    assert cfg.camera_obs.left_rgb.params["camera_spec"] == "calibrated"


def test_patched_base_leaves_cfgs_without_cameras_alone(fake_arena):
    base = import_base()
    arena.patch_embodiment_base(base, "calibrated")
    assert not hasattr(base.NoCameras().get_observation_cfg(), "camera_obs")


def test_install_after_import_patches_now(fake_arena):
    base = import_base()
    assert arena.install("ideal") is True
    assert base.EmbodimentBase().get_observation_cfg().camera_obs.left_rgb.params["camera_spec"] == "ideal"


def test_install_before_import_patches_on_import_once(fake_arena, monkeypatch):
    monkeypatch.setenv(arena.ENV_VAR, "calibrated")
    assert arena.install() is True and arena.install() is True
    assert sum(isinstance(f, arena._PatchOnImport) for f in sys.meta_path) == 1  # not installed twice
    import json  # noqa: F401  (another module passes the hook untouched)

    base = import_base()
    assert not any(isinstance(f, arena._PatchOnImport) for f in sys.meta_path)  # one shot
    assert base.EmbodimentBase().get_observation_cfg().camera_obs.left_rgb.func is RealisticImage


def test_hook_lets_a_missing_arena_fail_as_usual(fake_arena):
    (fake_arena / "isaaclab_arena" / "embodiments" / "embodiment_base.py").unlink()
    arena.install("calibrated")
    with pytest.raises(ModuleNotFoundError):
        import_base()


def run_autoload(fake_arena, env_value):
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), str(fake_arena)]))
    env.pop(arena.ENV_VAR, None)
    if env_value:
        env[arena.ENV_VAR] = env_value
    code = ("import sys, _dexbench_sim2real_camera_autoload; "
            "loaded = 'dexbench_sim2real_camera' in sys.modules; "
            "import isaaclab_arena.embodiments.embodiment_base as b; "
            "print(loaded, getattr(b.EmbodimentBase.get_observation_cfg, '_sim2real_camera_patched', False))")
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True).stdout


def test_autoload_switched_off_imports_nothing(fake_arena):
    assert run_autoload(fake_arena, None).split() == ["False", "False"]


def test_autoload_switched_on_patches_arena_in_a_new_process(fake_arena):
    assert run_autoload(fake_arena, "calibrated").split() == ["True", "True"]


def test_pth_file_imports_the_autoload_module():
    assert (ROOT / "dexbench_sim2real_camera.pth").read_text().strip() == "import _dexbench_sim2real_camera_autoload"
