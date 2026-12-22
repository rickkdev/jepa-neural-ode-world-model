# Part 2 · Continuous-time Neural ODE predictor

[Open the executed notebook](02_continuous_time_predictor.ipynb).

We reuse [Part 1's pendulum videos and JEPA](../01-jepa-video-encoder/),
freeze the trained clip encoder, and replace its prediction head with a
Neural ODE in latent space: `dz/dt = fθ(z)`. A small network learns which
direction the latent should move; an RK4 integrator advances it to the time we
ask for. The comparison model is a discrete MLP that learns the whole jump in
one call and receives the time gap as input.

Both predictors learn from the same standardized clip embeddings and the same
training pairs. At test time, different numbers of source frames are skipped
between clip endpoints to make uneven observation times. The frames within
each input clip still have the original spacing. During free rollouts, neither
predictor sees any video after the initial clip.

## Saved comparison

Held-out MSE in standardized latent units (lower is better):

| Predictor | Irregular one gap | Irregular rollout | Long rollout mean | At 6.08 s |
| --- | ---: | ---: | ---: | ---: |
| Discrete MLP | 0.1154 | 0.2894 | 1.2492 | 0.9964 |
| Neural ODE | 0.0440 | 0.1874 | 0.7948 | 1.3541 |

The ODE has lower error on irregular timestamps and lower average error over
the long rollout, but the discrete baseline is better at its final timestamp.
The notebook plots errors by horizon and explains how the comparison is set up.

## Run on CPU

Follow the [root setup instructions](../README.md#run-locally) to install
dependencies, then run these commands from `02-continuous-time-predictor/`:

```sh
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=180 02_continuous_time_predictor.ipynb
python -m pytest -q
```

The notebook regenerates the dataset and retrains the Part 1 encoder before
training both predictors. No checkpoint, external data, or GPU is needed.
See [`src/predictors.py`](src/predictors.py) for the models and RK4 solver and
[saved test results](test-results.txt) for the tests.
