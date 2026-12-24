# Part 3 · Action-conditioned latent ODE and gradient-based planning

[Open the executed notebook](03_action_conditioned_planning.ipynb).

We add bounded torque to [Part 1's pendulum](../01-jepa-video-encoder/) and
retrain its video JEPA on controlled clips. Then we freeze that encoder and give
[Part 2's Neural ODE](../02-continuous-time-predictor/) a new input:
`dz/dt = fθ(z, u)`. Each torque is held over one video frame interval. RK4
advances the latent state while keeping that torque constant.

Starting from a clip of the hanging pendulum, we ask for a sequence of torques
that ends near an encoded goal clip. One planner differentiates the score
through the solver; the other uses random shooting. Both score the same number
of candidate rollouts with the same bounds and objective (terminal latent MSE
plus torque effort and smoothness penalties). Neither sees the simulator
during search. After planning, we execute the chosen sequences in the simulator
to see how well the latent objective transfers.

## Saved comparison

On held-out clips, a linear probe of the frozen encoder achieves R² of
**0.8692** for sin(angle), **0.9305** for cos(angle), and **0.2909** for angular
velocity. The probe is a diagnostic only; it does not train either predictor
or inform either planner.

Held-out forecast MSE in standardized latent units (lower is better):

| Predictor | First 4 steps | First 16 steps |
| --- | ---: | ---: |
| Action-conditioned Neural ODE | 0.0862 | 0.2926 |
| Zero-action Neural ODE | 0.2301 | 0.7650 |

The zero-action baseline is trained on the same controlled trajectories but
never observes their actual torques. Neither predictor observes new video
after the initial clip.

Planning scores and simulator outcomes from a hanging start (lower is better):

| Task | Planner | Latent objective | Terminal goal error (rad) | Terminal speed (rad/s) | Closest approach (rad) |
| --- | --- | ---: | ---: | ---: | ---: |
| Swing-up (3.2 s) | Gradient | 0.0921 | 0.8042 | 4.0322 | 0.0119 |
| Swing-up (3.2 s) | Random shooting | 0.0424 | 0.5502 | 1.4209 | 0.4348 |
| Reach 45° (1.6 s) | Gradient | 0.0030 | 0.2269 | 0.1739 | 0.2269 |
| Reach 45° (1.6 s) | Random shooting | 0.0085 | 0.2450 | 0.3225 | 0.2392 |

The gradient plan passes very close to upright during swing-up, but neither
plan ends upright and still. Random shooting ends closer to upright and with
less speed. On the shorter task, gradients give the better latent score and
end closer to the target with less speed, though both plans undershoot. Lower
latent loss is useful for choosing a plan, not a guarantee of hitting a physical
target in a long open-loop rollout.

## Run on CPU

Follow the [root setup instructions](../README.md#run-locally) to install
dependencies, then run these commands from `03-action-conditioned-planning/`:

```sh
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=300 03_action_conditioned_planning.ipynb
python -m pytest -q
```

The notebook regenerates all data and trains the JEPA and both predictors from
scratch. No checkpoint, external data, or GPU is needed. See
[`src/controlled_pendulum.py`](src/controlled_pendulum.py) for the videos and
simulator, [`src/planning.py`](src/planning.py) for dynamics and planning, and
the [saved test results](test-results.txt).
