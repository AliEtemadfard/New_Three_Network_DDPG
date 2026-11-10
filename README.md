# Three-Network DDPG: stochastic Actor B

This branch continues the published `19a441d` snapshot with the successful B
experiment and its parameter search. Failed entropy/regularizer variants are
not included in this update. The inherited deterministic/DDPG baselines remain
for compatibility and comparison.

The Actor samples a bounded, state-dependent Gaussian:

\[
a=b+c\odot\tanh(\mu_\theta(s)+\exp(\ell_\theta(s))\odot\epsilon),
\quad \epsilon\sim\mathcal N(0,I).
\]

It maximizes **E[min(Qc(s,a), Qt(s,a))]**. Each Q minimizes its own detached
cross-bootstrap half-MSE:

\[
L_c=\tfrac12\mathbb E[(r+\gamma m\,\operatorname{sg}Q_t(s',a')-Q_c(s,a))^2],
\quad
L_t=\tfrac12\mathbb E[(r+\gamma m\,\operatorname{sg}Q_c(s',a')-Q_t(s,a))^2].
\]

The two Qs use separate replay minibatches and independent Adam optimizers.
All three directions are computed before any optimizer step. No policy entropy,
external action noise or Q regularizer is active. See [the exact algorithm](docs/ALGORITHM_B.md).
Legacy zero-valued config fields are accepted to load the saved B configuration;
they do not enable excluded experimental objectives.

## Run

Use Python 3.11 with the dependencies in `pyproject.toml`:

```powershell
python -m pip install -e ".[dev]"
jupyter lab
```

Select the project's GPU kernel for CUDA. The reference used PyTorch 2.7.1+cu118
and Gymnasium 1.1.1. Restart the kernel after source edits.

- [Main experiment](notebooks/main_experiment.ipynb): fresh B run, 500k steps.
  Enable `RUN_TRAINING=True` and run from the top.
- [Parameter search](notebooks/stochastic_actor_grid_search.ipynb): execute setup
  and preflight, set `ENABLE_TRAINING=True`, then execute **only the desired one
  of the five trial cells**. Each cell runs only its own combination and seeds.
  Running all cells after enabling training executes all five trials.

| Cell | Change from the B control |
|---|---|
| 1 | None |
| 2 | Actor LR: 2.5e-6 to 5e-6 |
| 3 | Both Q LRs: 5e-4 to 2.5e-4 |
| 4 | Initial pre-tanh std: 0.1 to 0.2 |
| 5 | Lower log-std bound: -5 to -4 |

Each trial has a 500k training-step budget. The candidate values are editable
in one configuration cell. One shared manifest and leaderboard keep results
comparable even when cells run in a different order. Completed trials are skipped;
interrupted trials restart fresh because replay contents are not checkpointed.
Change the search name when changing the plan. Training is disabled in saved files.

## Observed result and reporting

The [reference configuration](configs/case_b_reference.json) produced final return
**3085.53**, best scheduled mean **3762.87** at 480k, and last-ten mean **3542.90**.
These are observations from one training seed, not a statistical superiority claim.
See the [summary](results/case_b_seed1_summary.json) and
[50 scheduled evaluations](results/case_b_seed1_evaluations.csv).
The four parameter candidates have not completed long-run validation.

The compact path omits unused Q forwards and per-step scalar reporting, retaining
every optimizer update and finite checks. Tests compare full and compact weights,
Adam state and RNG state. Evaluation and diagnostic schedules are preserved.
Metrics are recorded every 500 steps; plots are generated at completion.
`best.pt` preserves the best deterministic evaluation; `last.pt` supports resume.
No checkpoints, full training logs or generated media are included in Git.

```powershell
python -m pytest -q
python -m ruff check src tests
python -m ruff format --check src tests
```
