# Physics-Environments

[![Smoke Tests](https://github.com/HenningBeyer/Physics-Environments/actions/workflows/smoke.yml/badge.svg)](https://github.com/HenningBeyer/Physics-Environments/actions/workflows/smoke.yml)
[![License: MIT](https://img.shields.io/github/license/HenningBeyer/Physics-Environments?style=flat)](LICENSE)
![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-3776AB?style=flat&logo=python&logoColor=white)
![JAX / Jumanji](https://img.shields.io/badge/JAX-Jumanji-00A67E?style=flat)

A JAX-accelerated, [Jumanji](https://github.com/instadeepai/jumanji)-compatible *n*-rod cart-pendulum reinforcement learning environment, paired with custom [Stoix](https://github.com/EdanToledo/Stoix) environment configurations (`cart_1_pendulum` through `cart_6_pendulum`) and training/benchmark notebooks.

This repository is the JAX/Jumanji successor to [`RL_Pendulum_Physics_Environment`](https://github.com/HenningBeyer/RL_Pendulum_Physics_Environment).

## Repository Structure

```text
Physics-Environments/
├── physics_environments/
│   ├── pyproject.toml                       # Editable package definition
│   ├── physics_environments/
│   │   ├── __init__.py                      # Registers `cart_n_pendulum-v1` in Jumanji
│   │   ├── version.py
│   │   └── envs/rl_pendulum/
│   │       ├── env.py                       # RLCartPendulumEnvironment (Jumanji + Diffrax Tsit5)
│   │       ├── generator.py                 # DefaultGenerator, UniformGenerator, BenchmarkGenerator
│   │       ├── reward.py                    # DefaultRewardFn
│   │       ├── done.py                      # TerminateDoneFn, TruncateDoneFn
│   │       ├── viewer.py                    # PendulumViewer
│   │       └── cart_pendulum_math/          # Symbolic/pre-solved n-rod equations of motion
│   └── experiments/                         # Training & JAX/Numba/NumPy speed benchmark notebooks
└── Stoix/                                   # Upstream Stoix copy with custom cart_{1..6}_pendulum Hydra configs
    └── stoix/configs/env/jumanji/cart_{1..6}_pendulum.yaml
```

## Environment Summary (`cart_n_pendulum-v1`)

- **Dynamics:** Continuous-time *n*-rod cart-pendulum integrated in JAX via `diffrax.Tsit5` using pre-solved symbolic equations (`robotic_eq_solutions.py`).
- **Action:** 1D continuous horizontal cart acceleration $a_x$.
- **Observation:** $18n + 4$ features (4 base features + $9n$ angular features + $9n$ rod-to-cart distance features).
- **Reward:** Mean cosine of all rod angles ($1$ upright, $0$ hanging), with a boundary-collision penalty.
- **Termination:** Track boundary collision or reaching episode horizon `t_episode`.

## Quick Start

Install the `physics_environments` package in editable mode (and optionally the bundled `Stoix` copy):

```bash
pip install -e ./physics_environments
# Optional: install Stoix dependencies to run the Stoix Hydra configs
pip install -e ./Stoix
```

Basic Jumanji usage:

```python
import jumanji
import physics_environments  # registers "cart_n_pendulum-v1"

env = jumanji.make("cart_n_pendulum-v1")
```

To train with Stoix, use the Hydra environment configs in `Stoix/stoix/configs/env/jumanji/cart_{1..6}_pendulum.yaml` (see `physics_environments/experiments/` for complete notebook runs).

## License & Third-Party Attribution

- Original environment code under `physics_environments/` is licensed under the **MIT License** (see [`LICENSE`](LICENSE)).
- `Stoix/` is adapted from [EdanToledo/Stoix](https://github.com/EdanToledo/Stoix) under the **Apache License 2.0** (see [`Stoix/LICENSE`](Stoix/LICENSE) and [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md) for the list of custom Hydra config additions).
