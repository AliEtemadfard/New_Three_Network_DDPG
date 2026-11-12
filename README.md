# New Three-Network DDPG

Notebook-centered HalfCheetah experiments with an independently trained Actor,
Critic and Target Critic. The current Q objective is **shared full residual**:

```text
D  = r + gamma * mask * Qt(s', sampled_policy_action) - Qc(s,a)
D' = r + gamma * mask * Qc(s', sampled_policy_action) - Qt(s,a)
L  = 0.5 * mean(D^2 + D'^2)
```

Each Q minimizes this same population loss on its own replay minibatch. Both
current and next outputs of the selected Q carry gradients; the other Q and policy
sample are fixed. All three directions are computed before optimizer steps.
The Target Critic has its own Adam optimizer. The stochastic Actor maximizes
`mean(min(Qc(s,a), Qt(s,a)))`; evaluation uses tanh(mean).

## Three modes, six Q learning rates

Open [loss_ablation_grid_search.ipynb](notebooks/loss_ablation_grid_search.ipynb).

| Mode | Addition to each Q loss | Trial cells |
|---|---|---|
| Baseline | None | 01?06 |
| Q-action entropy | -0.01 mean(H(softmax(Q(s,a_k)/1))), K=16 uniform bounded actions per state | 07?12 |
| Q regularization | beta(t) sqrt(mean(Q(s,a_replay)^2)) | 13?18 |

Six **shared Critic/Target Critic LRs**:
`2.5e-5, 5e-5, 1e-4, 2e-4, 3e-4, 5e-4`.
Actor LR stays `2.5e-6` to isolate Q-step sensitivity. The smaller rates probe the
new next-state gradient paths; the former `5e-4` endpoint is retained. They are
candidates, not established optima. RMS beta stays 0.01 through 25k warmup, then
decays linearly to zero at the fixed 500k horizon. Each Q's own replay-action
outputs receive the penalty. The Actor loss is unchanged.

All modes use the same stochastic Actor, seeds, sampling streams, architecture,
replay, warmup, updates and evaluation. Seed 1 is the default:
**18 x 500k = 9M training interactions**, plus evaluation. Additional training seeds
receive distinct initialization/policy streams paired across combinations.
One training seed provides an exploratory comparison.

The entropy formula/settings come from the previous positive Q-action entropy run.
That run was interrupted and used a deterministic Actor and the older Q loss.
It does not establish success for this adaptation. Policy entropy and automatic
alpha tuning have been removed. [Formulas and evidence](docs/SHARED_FULL_RESIDUAL.md).

1. Restart the `new-three-network-ddpg-gpu` kernel after source changes.
2. Run setup, configuration, plan and preflight.
3. Set `ENABLE_TRAINING=True`, then execute a desired numbered trial cell.
4. For all 18 sequential trials, also set `RUN_ALL=True` and use the full-grid cell.

Planning creates no run directories and starts no training. Saved switches are off.
Edit [grid settings](configs/loss_ablation_grid.json) and the shared
[reference configuration](configs/shared_full_residual_reference.json); use a new
search name after changing the design. Each independent cell runs only its own
combination and retains the full manifest/leaderboard. Completed trials are skipped;
interrupted trials restart fresh because replay is not checkpointed.

Reports under `outputs/grid_searches/<search_name>/` include `manifest.json`,
`trial_results.csv` and `leaderboard.csv`. Only fully completed combinations rank,
using the last ten actual evaluations. Reports identify all LRs, Q loss,
entropy settings and RMS schedule. Non-finite updates and repeated mean-policy
saturation stop the affected trial without claiming completion.

## Other maintained entry points

[main_experiment.ipynb](notebooks/main_experiment.ipynb) prepares the current
unregularized stochastic control using the same reference JSON. Training is
disabled until `RUN_TRAINING=True`. Legacy semi-gradient checkpoints are rejected.
A same-config resume refills replay; it is not an exact continuation.

[ddpg_experiment.ipynb](notebooks/ddpg_experiment.ipynb) and
`src/three_network_ddpg/standard_ddpg/` retain the separate standard DDPG comparison.
Deterministic conservative/Q-entropy/RMS library modes remain for numerical checks.
The ablation grid always uses the stochastic Actor.

## Setup and checks

```powershell
conda env create -f environment.yml
conda activate new-three-network-ddpg
python -m pip install -e ".[dev]"
jupyter lab
```

For an existing CUDA environment, select its matching Jupyter kernel. Preflight
prints interpreter, package path, source hash and device. Explicit CUDA requests
fail when unavailable rather than silently changing the experiment to CPU.

```powershell
python -m pytest
python -m ruff check src tests
python -m ruff format --check src tests
```

Tests cover full-residual gradients, masks, pre-update ordering, isolated Q penalties,
full/compact weights/Adam/RNG equality, selected cells, checkpoints, reporting and
short environment runs. These mechanical checks do not establish reward improvement.

Superseded notebooks, unused objective branches, no-op beta fields and temporary
test/cache files were removed. Real saved research outputs/checkpoints are retained
and ignored by Git. [Cleanup scope](docs/SHARED_FULL_RESIDUAL.md#cleanup).
