# JEPA + Neural ODE world model

Build a small world model in three CPU-friendly PyTorch notebooks. The world is
a pendulum, but the model starts with video, not the simulator's coordinates.

A **Joint-Embedding Predictive Architecture (JEPA)** learns to predict a
representation of future observations rather than reconstructing their pixels.
A **Neural ODE** learns how that representation changes continuously in time.
Once the dynamics also depend on actions, we can try candidate actions in the
model before applying them in the simulator.

| Part | Notebook | Exercise |
| --- | --- | --- |
| 1 · Dec 20 | [JEPA video encoder](01-jepa-video-encoder/01_jepa_video_encoder.ipynb) | Render pendulum clips, predict future embeddings with a moving-average target, and linearly probe the encoder for angle and angular velocity. |
| 2 · Dec 22 | [Continuous-time Neural ODE predictor](02-continuous-time-predictor/02_continuous_time_predictor.ipynb) | Freeze the video encoder and compare a latent Neural ODE with a discrete MLP on uneven timestamps and long rollouts. |
| 3 · Dec 24 | [Action-conditioned latent ODE and gradient-based planning](03-action-conditioned-planning/03_action_conditioned_planning.ipynb) | Give the latent ODE a torque input, plan actions by differentiating through its rollout, and compare with random shooting in the simulator. |

**The three-part series is complete.** All notebooks generate their own data;
no GPU or external dataset is needed. See
[`pendulum.py`](01-jepa-video-encoder/pendulum.py) for the simulation and
rendering and [`jepa.py`](01-jepa-video-encoder/jepa.py) for the model and probe.
See the [Part 2 README](02-continuous-time-predictor/README.md) for reproduction
commands and the predictor comparison, and the
[Part 3 README](03-action-conditioned-planning/README.md) for the controlled
forecast and planning comparisons.
For a hands-on introduction to ODE solvers and learned dynamics, see
[Neural ODEs from Scratch](https://github.com/rickkdev/neural-odes-from-scratch).

## Follow-up project

[Does knowing gravity improve a forecast from video?](04-physics-aware-forecasting/)
Compare two Neural ODEs using the same frozen JEPA encoder. Limit the
labelled trajectories available to learn acceleration, then check whether
supplying the gravity term helps over four seconds without new observations.

## Run locally

From the repository root, with Python 3.10+:

```sh
python -m venv .venv
source .venv/bin/activate
# Linux CPU-only PyTorch; on other platforms use pytorch.org's instructions.
python -m pip install "torch>=2.2,<3" --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
cd 01-jepa-video-encoder
jupyter lab
```

All three notebooks include their executed outputs. To reproduce Part 1 and run its
tests, run these commands from `01-jepa-video-encoder/`:

```sh
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 01_jepa_video_encoder.ipynb
python -m pytest -q
```

See the [saved test results](01-jepa-video-encoder/test-results.txt).
