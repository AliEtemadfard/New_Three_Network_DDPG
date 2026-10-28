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

For mechanical verification only (not scientific training):

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
```
