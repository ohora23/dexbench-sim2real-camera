"""Imported by ``dexbench_sim2real_camera.pth`` in every Python process; a no-op unless switched on.

Kept outside the package so that a process without ``DEXBENCH_SIM2REAL_CAMERA`` imports nothing but ``os``.
"""

import os

if os.environ.get("DEXBENCH_SIM2REAL_CAMERA"):
    from dexbench_sim2real_camera.arena import install

    install()
