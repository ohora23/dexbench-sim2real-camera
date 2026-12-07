"""Without Isaac Lab (the host venv), a two-name stub stands in for ``ManagerTermBase`` and ``mdp.image``.

Tests that need the real Isaac Lab check ``REAL_ISAACLAB`` and skip on the host; run them in the Isaac Sim
container (``make test-isaac``).
"""
import importlib.util
import sys
import types

REAL_ISAACLAB = importlib.util.find_spec("isaaclab") is not None

if not REAL_ISAACLAB:
    class _ManagerTermBase:
        def __init__(self, cfg, env):
            self.cfg, self._env = cfg, env

    def _module(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    _module("isaaclab")
    _module("isaaclab.managers", ManagerTermBase=_ManagerTermBase)
    _module("isaaclab.envs", mdp=_module("isaaclab.envs.mdp", image=None))
