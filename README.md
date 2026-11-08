# New Three-Network DDPG

A notebook-centered implementation of a semi-gradient conservative
actor / critic / target-critic algorithm.

The Critic and Target Critic use independently sampled minibatches and fixed
cross-bootstrap values during their respective updates:

```text
D  = r + gamma * mask * Q_target(s', actor(s')) - Q_critic(s, a)
D' = r + gamma * mask * Q_critic(s', actor(s')) - Q_target(s, a)
L_critic = 0.5 * mean(D^2)       # stop-gradient through Q_target next
L_target = 0.5 * mean(D'^2)      # stop-gradient through Q_critic next
```

The Actor maximizes mean Q minus a weighted absolute disagreement penalty.
All three networks use distinct initialization seeds. A third, independent diagnostic minibatch
measures the whiteboard first-order decrease inequality, its Adam-step analogue,
and the actual held-out objective change before and after an update. A configurable
guard stops a run cleanly after repeated evaluations with excessive action saturation.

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

The standard baseline follows the [original DDPG paper](https://arxiv.org/abs/1509.02971) actor/critic and target-network equations and the [OpenAI Spinning Up PyTorch DDPG](https://spinningup.openai.com/en/latest/algorithms/ddpg.html) defaults and update schedule. Its implementation is isolated under `src/three_network_ddpg/standard_ddpg/`; environment, replay, evaluation, metrics, checkpoint, and comparison plotting infrastructure is shared.

Results are written to `outputs/<experiment-name>/<run-id>/`. Each run contains the resolved configuration, compact CSV metrics, a final summary, the generated figures, and (when enabled) one rotating `checkpoints/last.pt`. Figures are refreshed in place after every 10% of training and at completion. The notebook shows throttled progress and includes a dedicated cell for resuming an interrupted run in the same directory. Replay contents are not checkpointed, so a resumed session refills replay before optimization continues.

For mechanical verification only (not scientific training):

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
```
