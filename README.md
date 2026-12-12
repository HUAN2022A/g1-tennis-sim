<div align="center">

# 🎾 G1 Tennis Sim

### Unitree G1 Humanoid Tennis Motion Tracking & MJX Residual RL Simulation

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache%202.0-green.svg?style=flat-square" alt="License"></a>
  <img src="https://img.shields.io/badge/Simulator-MuJoCo%20%2F%20MJX-blue.svg?style=flat-square" alt="MuJoCo / MJX">
  <img src="https://img.shields.io/badge/Robot-Unitree%20G1%20(29%20DOF)-orange.svg?style=flat-square" alt="Unitree G1">
  <a href="https://arxiv.org/abs/2606.03985"><img src="https://img.shields.io/badge/Base-Humanoid--GPT%20(CVPR%202026)-4b44ce.svg?style=flat-square" alt="Humanoid-GPT Base"></a>
</p>

<p align="center">
  <img src="storage/assets/teaser.png" width="100%" alt="Unitree G1 Motion Tracking Teaser">
</p>

</div>

---

## 📖 Overview

**G1 Tennis Sim** is a physics-based humanoid tennis simulation and residual reinforcement learning (RL) testbed for the **29-DOF Unitree G1** humanoid robot, built on top of the frozen whole-body motion-tracking base from **[Humanoid-GPT (CVPR 2026)](https://qizekun.github.io/Humanoid-GPT/)**.

This repository extends the upstream motion-tracking inference stack with:

- **Racket, Ball & Court Physics in MuJoCo / MJX**: Full ball trajectory simulation, racket-face orientation calibration, net geometry (`x = 3.0 m`), and offscreen demo recording.
- **Progressive Tennis State-Machine Controllers (`V0` → `V3`)**: Stationary swing timing (`tennis_v0_stationary.py`), robust ball-trajectory prediction (`tennis_v1_robust.py`), clip selection (`tennis_v2_clipselect.py`), and walk-to-intercept (`tennis_v3_walk_intercept.py`).
- **GPU-Batched MJX / JAX Residual PPO (`rl/`)**: Flax port of the frozen ONNX tracking policy (`pns_wo_priv264`, `136→2048→1024→512→29 + SiLU`), JAX ball observation & intercept pipeline (`rl/ball_obs_jax.py`), batched MJX tennis environment (`rl/tennis_env.py`), and right-wrist 3-DOF residual PPO (`rl/residual.py`, `rl/train_ppo.py`).
- **Rigorous Benchmarking & Failure Analysis**: Controlled 1,000-ball evaluations against [LATENT (arXiv:2603.12686v1)](https://arxiv.org/abs/2603.12686) under matched `SR@2.5m` definitions (`docs/LATENT_SR_COMPARISON.md`), diagnosing wrist-only action-authority limits to guide Stage-3 design (`docs/RL_STAGE3_PLAN.md`).

---

## 📊 Key Experimental Findings

| Experiment / Metric | Result | Notes & Reference |
|---|---|---|
| **V1 Zero-Residual Baseline** | **62.0%** contact rate | 200-ball probe (`σ = 5 mm`), frozen `pns_wo_priv264` (`docs/RL_STAGE1.md`) |
| **Stage-1/2 Wrist Residual PPO** (`ACTION_R_DIM=3`) | **96.2%** contact rate (`962/1000`) | Strong contact boost; over-net rate (`landing_x > 3.0 m`): **51.8%** (`518/1000`) |
| **Target Accuracy (`SR@2.5m`, LATENT-matched)** | **15.6%** all / **26.3%** over-net | Mean landing distance **4.54 m** (over-net **3.68 m**); `1000`-ball evaluation (`docs/LATENT_SR_COMPARISON.md`) |
| **Diagnostic Takeaway** | Structural action-authority gap | Right-wrist 3-DOF reachable set covers only **8.1%** of the target box; motivates Stage-3 whole-body/trajectory-level authority (`docs/RL_STAGE3_PLAN.md`) |

---

## 📦 Installation

### Prerequisites

- Python `3.11` or `3.12` (managed via [`uv`](https://docs.astral.sh/uv/) or Conda)
- NVIDIA GPU with CUDA 12.x for GPU-accelerated MJX training (macOS / CPU supported for unit tests & visualization via `mjpython`)

### Quick Start

```bash
git clone https://github.com/HUAN2022A/g1-tennis-sim.git
cd g1-tennis-sim

# Recommended (uv)
uv sync --extra cuda   # or: uv sync --extra cpu

# Alternative (pip / conda)
pip install -e ".[cuda]"   # or ".[cpu]" on macOS/CPU
```

> **Note (GPU precision)**: When running JAX/MJX training or regression tests on NVIDIA Ada/Ampere GPUs, set `JAX_DEFAULT_MATMUL_PRECISION=highest` so the Flax port of the frozen tracking policy matches ONNX f64 reference precision (`~1e-5` instead of TF32 drift).

---

## 🚀 Usage

### 1. Tennis Simulation & State-Machine Scripts

```bash
# Stationary / robust / clip-selection / walk-to-intercept tennis scripts
uv run python scripts/tennis_v0_stationary.py
uv run python scripts/tennis_v1_robust.py
uv run python scripts/tennis_v2_clipselect.py
uv run python scripts/tennis_v3_walk_intercept.py

# Hit-rate test & offscreen demo video recorder
uv run python scripts/tennis_hit_test.py
uv run python scripts/record_tennis_demo.py
```

### 2. MJX Residual PPO Training, Evaluation & Regression Tests

```bash
# Smoke test (verify calibration trajectory & finite losses)
JAX_DEFAULT_MATMUL_PRECISION=highest uv run python rl/train_ppo.py --smoke

# Full RL regression suite
JAX_DEFAULT_MATMUL_PRECISION=highest uv run python tests/test_rl_ball.py
JAX_DEFAULT_MATMUL_PRECISION=highest uv run python tests/test_rl_env.py
JAX_DEFAULT_MATMUL_PRECISION=highest uv run python tests/test_rl_policy.py
JAX_DEFAULT_MATMUL_PRECISION=highest uv run python tests/test_rl_train.py

# Train residual PPO policy on GPU
JAX_DEFAULT_MATMUL_PRECISION=highest uv run python rl/train_ppo.py \
  --train --num-envs 512 --total-iters 2000 --eval-interval 10 --eval-balls 200 --seed 0

# Evaluate a saved checkpoint
JAX_DEFAULT_MATMUL_PRECISION=highest uv run python rl/train_ppo.py \
  --eval --ckpt storage/ckpts/rl/residual_ppo.pkl --n-balls 200
```

### 3. Upstream Humanoid-GPT Motion Tracking & Deployment

```bash
# Interactive Gradio demo
python -m scripts.app

# Track motion trajectories with the ONNX policy
G1_VERSION=5010 python -m scripts.inference --onnx_track storage/ckpts/pns_wo_priv264.onnx --track_dir storage/test

# Parallel evaluation & visualization
python -m scripts.eval_parallel --onnx_track storage/ckpts/pns_wo_priv264.onnx --track_dir storage/test --workers 32 --privileged
python -m scripts.vis --path storage/test
```

Real-robot deployment guides remain available under [`deploy/DEPLOY.md`](deploy/DEPLOY.md).

---

## 📁 Project Structure & Documentation

```text
g1-tennis-sim/
├── rl/            # MJX/JAX tennis environment, ball obs, frozen Flax policy, wrist residual PPO
├── scripts/       # Tennis V0–V3 controllers, demo recorder, ONNX export, inference & Gradio app
├── tracking/      # Humanoid-GPT ONNX policy wrapper, keypoint conversion & tracking metrics
├── docs/          # Experiment reports, RL Stage-1/3 plans, LATENT SR@2.5m comparison & handoffs
├── tests/         # Regression tests for ball kinematics, MJX env, Flax↔ONNX parity & PPO
├── deploy/        # Unitree G1 simulation & real-robot deployment modules
├── utils/         # MuJoCo / MJX utilities, transforms, rendering
└── storage/       # G1 robot assets, checkpoints & test trajectories
```

Key design and experiment documents:
- [`docs/RL_STAGE1.md`](docs/RL_STAGE1.md) — Stage-1 right-wrist residual PPO design, runbook, and JAX/MJX pitfalls
- [`docs/LATENT_SR_COMPARISON.md`](docs/LATENT_SR_COMPARISON.md) — 1,000-ball `SR@2.5m` comparison against LATENT & root-cause analysis
- [`docs/RL_STAGE3_PLAN.md`](docs/RL_STAGE3_PLAN.md) — Stage-3 architecture plan for overcoming wrist-only authority limits
- [`docs/TENNIS_STATE_MACHINE_PLAN.md`](docs/TENNIS_STATE_MACHINE_PLAN.md) — State-machine design for tennis interception
- [`docs/TECHNICAL_REPORT.md`](docs/TECHNICAL_REPORT.md) — Technical overview of the Humanoid-GPT base stack

---

## 🙏 Upstream Credit & Citation

This project is built on **[Humanoid-GPT: Scaling Data and Structure for Zero-Shot Motion Tracking (CVPR 2026)](https://github.com/GalaxyGeneralRobotics/Humanoid-GPT)**, [MuJoCo / MJX](https://mujoco.org/), [JAX / Flax](https://github.com/jax-ml/jax), and the [Unitree G1](https://www.unitree.com/) platform.

```bibtex
@article{humanoid-gpt26,
    title     = {Humanoid-GPT: Scaling Data and Structure for Zero-Shot Motion Tracking},
    author    = {Qi, Zekun and Chen, Xuchuan and Liu, Dairu and Lin, Chenghuai and Lian, Yunrui and
                 Liang, Sikai and Zhang, Zhikai and Guan, Yu and Wang, Jilong and Zhang, Wenyao and
                 Yu, Xinqiang and Wang, He and Yi, Li},
    journal   = {arXiv preprint arXiv:2606.03985},
    year      = {2026}
}
```

## 📄 License

Licensed under the [Apache License 2.0](LICENSE).
