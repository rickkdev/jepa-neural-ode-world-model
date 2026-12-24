# Does knowing gravity improve a forecast from video?

[Open the executed CPU notebook](04_physics_aware_forecasting.ipynb).

Watch four grayscale frames, then predict the pendulum angle for four
seconds without seeing another frame. Both models use [Part 1's JEPA](../01-jepa-video-encoder/)
and a shared supervised readout of angle and speed. Both integrate with
[Part 2's RK4 solver](../02-continuous-time-predictor/src/predictors.py).
Only the acceleration law changes: learn it all, or supply gravity and
learn a residual. Neither model is given the damping coefficient.

## Saved run

Mean absolute angular error in radians over 128 unseen trajectories and
50 future frames per trajectory. Lower is better.

| Dynamics training trajectories | Initial state | Learned | Gravity + residual |
| ---: | --- | ---: | ---: |
| 12 | Video | 0.1758 | 0.1783 |
| 12 | Simulator control | 0.0134 | 0.0222 |
| 1 | Video | 0.3731 | 0.1963 |

Gravity helped when the dynamics network saw just one trajectory, not
with twelve. The control shows how much both forecasts improve when
they start from exact coordinates instead of estimates. The data limit
applies **only to dynamics**: JEPA pretraining and readout calibration
use 96 training videos throughout. These are single-seed examples, not
evidence for a general sample threshold.

## Run locally

Follow the [root setup](../README.md#run-locally), then run from this folder:

```sh
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 04_physics_aware_forecasting.ipynb
python -m pytest -q
```

The notebook generates all data and trains from scratch. See the
[forecast functions](forecast.py) and [saved tests](test-results.txt).
