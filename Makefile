# Developer entry points. Host: .venv (stubbed Isaac Lab, CUDA required). Isaac Sim container: `make test-isaac`.
PY := .venv/bin/python
export PYTEST_DISABLE_PLUGIN_AUTOLOAD := 1

.PHONY: test cov lint test-isaac
test:        ## suite on the host venv
	$(PY) -m pytest tests -p pytest_cov
cov:         ## suite + line/branch coverage (fails under 90 %)
	$(PY) -m pytest tests -p pytest_cov --cov --cov-report=term-missing
lint:        ## ruff: errors, import order, docstrings (google style)
	.venv/bin/ruff check dexbench_sim2real_camera tests _dexbench_sim2real_camera_autoload.py
test-isaac:  ## inside the Isaac Sim container, with the real Isaac Lab (adds its term-argument check)
	/isaac-sim/python.sh -m pytest tests
