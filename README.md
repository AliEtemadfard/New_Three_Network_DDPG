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

Open `notebooks/main_experiment.ipynb`, select the **Python (new-three-network-ddpg)** kernel, edit the single `EXPERIMENT` cell, and run the notebook cells in order. Training starts only when you run the labeled training cell.

Results are written to `outputs/<experiment-name>/<run-id>/`. Each run contains the resolved configuration, compact CSV metrics, a final summary, three figures, and (when enabled) one rotating `checkpoints/last.pt`. The notebook shows throttled progress and includes a dedicated cell for resuming an interrupted run in the same directory. Replay contents are not checkpointed, so a resumed session refills replay before optimization continues.

For mechanical verification only (not scientific training):

```powershell
python -m pytest
python -m ruff check .
python -m ruff format --check .
```
