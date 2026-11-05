# New Three-Network DDPG

A notebook-centered implementation of the optimized actor / critic / target-critic algorithm

## Windows setup

```powershell
git clone https://github.com/AliEtemadfard/New_Three_Network_DDPG.git
cd New_Three_Network_DDPG
conda env create -f environment.yml
conda activate new-three-network-ddpg
python -m pip install -e .
jupyter lab
```

Open `notebooks/main_experiment.ipynb` for the optimized three-network algorithm, or `notebooks/ddpg_experiment.ipynb` for the standard DDPG baseline. Select the **Python (new-three-network-ddpg)** kernel, edit the single `EXPERIMENT` cell, and run the notebook cells in order. Training starts only when you run the labeled training cell.

For the updated three-person search without the Critic agreement term, open `notebooks/no_agreement_grid_search.ipynb`; each assigned cell runs the same eight learning-rate trials sequentially, and the final cells display and compare the saved figures.

The standard baseline follows the [original DDPG paper](https://arxiv.org/abs/1509.02971) actor/critic and target-network equations and the [OpenAI Spinning Up PyTorch DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html) defaults and update schedule. Its implementation is isolated under `src/three_network_ddpg/standard_ddpg/`; environment, replay, evaluation, metrics, checkpoint, and comparison plotting infrastructure is shared.

Results are written to `outputs/<experiment-name>/<run-id>/`. Each run contains the resolved configuration, compact CSV metrics, a final summary, the generated figures, and (when enabled) one rotating `checkpoints/last.pt`. Figures are refreshed in place after every 10% of training and at completion. The notebook shows throttled progress and includes a dedicated cell for resuming an interrupted run in the same directory. Replay contents are not checkpointed, so a resumed session refills replay before optimization continues.

## Exploration controls

Gaussian behavior noise is bounded by the environment action limits:

$$a_b=\operatorname{clip}\!\left(\mu_\theta(s)+\epsilon,\ a_{\min},a_{\max}\right),\qquad
\epsilon\sim\mathcal N\!\left(0,(\sigma_t a_{\mathrm{scale}})^2\right).$$

`scheduled_gaussian` makes $\sigma_t$ explicit by training phase and records its configured scale, the applied normalized action distance, and the fraction clipped at the action bounds. Adaptive parameter noise instead samples a behavior actor once per episode,

$$\tilde\theta=\theta+\xi,\qquad a_b=\mu_{\tilde\theta}(s),$$

then adapts the parameter scale using the RMS action distance from the clean actor. Optional bounded resampling keeps the initial episode perturbation within a requested action-distance band. The clean training actor, objectives, rewards, and replay tuple format are unchanged, and exploration state is checkpointed.

These modes make exploration bounded, measurable, reproducible, and suitable for controlled ablations. The completed HalfCheetah trials did not establish a return advantage for late Gaussian reheating or the tested parameter-noise variants, so they remain opt-in research controls rather than claimed performance improvements; fixed Gaussian noise with $\sigma=0.10$ remains the default.

For mechanical verification only (not scientific training):

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
```
