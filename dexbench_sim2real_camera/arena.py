"""Isaac Lab Arena hook-up (DexBench and other Arena-based benchmarks), switched by one environment variable.

With ``DEXBENCH_SIM2REAL_CAMERA`` set to a ``CameraConfig`` preset name or a ``camera_config.json`` path, every
Arena embodiment's ``camera_obs`` group gets its RGB terms routed through ``isaaclab_bridge.RealisticImage``:
policies and camera videos then see real-camera frames. Unset, nothing changes.

No benchmark code is edited: the installed package ships ``dexbench_sim2real_camera.pth``, which makes every
Python process (evaluation runners start child processes) import ``_dexbench_sim2real_camera_autoload``; that reads
the variable and, if set, calls ``install``. ``install`` waits for Arena's ``embodiment_base`` module to be
imported and then wraps ``EmbodimentBase.get_observation_cfg``, the one place Arena builds ``camera_obs``; Arena,
Isaac Lab and torch are therefore never imported early.
"""

from __future__ import annotations

import functools
import importlib.abc
import importlib.util
import os
import sys

ENV_VAR = "DEXBENCH_SIM2REAL_CAMERA"
TARGET = "isaaclab_arena.embodiments.embodiment_base"
_PATCHED = "_sim2real_camera_patched"


def patch_embodiment_base(module, camera_spec):
    """Wrap ``module.EmbodimentBase.get_observation_cfg`` so its ``camera_obs`` RGB terms go through the effects.

    Args:
        module: Arena's ``embodiment_base`` module (or any module with an ``EmbodimentBase`` class).
        camera_spec: ``isaaclab_bridge.load_camera_config``'s ``spec``.

    Returns:
        True if this call wrapped it, False if it was wrapped already.
    """
    base = module.EmbodimentBase
    original = base.get_observation_cfg
    if getattr(original, _PATCHED, False):
        return False

    @functools.wraps(original)
    def get_observation_cfg(self):
        cfg = original(self)
        group = getattr(cfg, "camera_obs", None)
        if group is not None:
            from .isaaclab_bridge import wrap_camera_terms

            wrap_camera_terms(group, camera_spec)
        return cfg

    setattr(get_observation_cfg, _PATCHED, True)
    base.get_observation_cfg = get_observation_cfg
    return True


class _PatchOnImport(importlib.abc.MetaPathFinder):
    """One-shot post-import hook: lets ``TARGET`` load normally, then patches it."""

    def __init__(self, camera_spec):
        self.camera_spec = camera_spec

    def find_spec(self, name, path=None, target=None):
        """Find ``TARGET`` through the other finders and patch it after it executes; ignore every other module."""
        if name != TARGET:
            return None
        sys.meta_path.remove(self)  # one shot, and no recursion through find_spec below
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_and_patch(module):
            exec_module(module)
            patch_embodiment_base(module, self.camera_spec)

        spec.loader.exec_module = exec_and_patch
        return spec


def install(camera_spec=None):
    """Patch Arena now if its ``embodiment_base`` is loaded, else as soon as it is imported.

    Args:
        camera_spec: ``isaaclab_bridge.load_camera_config``'s ``spec``; default: the ``ENV_VAR`` environment
            variable.

    Returns:
        False if there is no spec (nothing installed), else True.
    """
    camera_spec = camera_spec or os.environ.get(ENV_VAR)
    if not camera_spec:
        return False
    if TARGET in sys.modules:
        patch_embodiment_base(sys.modules[TARGET], camera_spec)
    elif not any(isinstance(f, _PatchOnImport) for f in sys.meta_path):
        sys.meta_path.insert(0, _PatchOnImport(camera_spec))
    return True
