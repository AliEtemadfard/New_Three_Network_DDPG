from dataclasses import replace

import numpy as np
import pytest
import torch

from three_network_ddpg.trainer import Trainer


def test_interrupted_train_cannot_restart_with_retained_state(small_config, tmp_path, monkeypatch):
    trainer = Trainer(replace(small_config, output_root=str(tmp_path))).build()

    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(trainer, "_run", interrupt)
    with pytest.raises(KeyboardInterrupt):
        trainer.train(show_progress=False)
    before = list(tmp_path.glob("*/*/config.json"))
    with pytest.raises(RuntimeError, match="newly built Trainer"):
        trainer.train(show_progress=False)
    assert list(tmp_path.glob("*/*/config.json")) == before


def test_populated_replay_is_rejected_before_start_or_resume(small_config, tmp_path):
    trainer = Trainer(replace(small_config, output_root=str(tmp_path))).build()
    trainer.replay_buffer.add(np.zeros(3), np.zeros(1), 0.0, np.zeros(3), False, False)
    with pytest.raises(RuntimeError, match="empty replay"):
        trainer.train(show_progress=False)
    with pytest.raises(RuntimeError, match="empty replay"):
        trainer.resume(show_progress=False)
    assert not list(tmp_path.iterdir())


def test_rebuild_resets_networks_replay_and_action_randomness(small_config):
    config = replace(small_config, warmup_steps=10)
    trainer = Trainer(config).build()
    expected_weights = [p.detach().clone() for p in trainer.algorithm.actor.parameters()]
    expected_action = trainer._select_action(np.zeros(3), 0)
    trainer._select_action(np.zeros(3), 1)
    with torch.no_grad():
        next(trainer.algorithm.actor.parameters()).add_(1.0)
    trainer.replay_buffer.add(np.zeros(3), np.zeros(1), 0.0, np.zeros(3), False, False)
    trainer.build()
    trainer.assert_fresh_run()
    assert len(trainer.replay_buffer) == 0
    np.testing.assert_array_equal(trainer._select_action(np.zeros(3), 0), expected_action)
    for actual, expected in zip(
        trainer.algorithm.actor.parameters(), expected_weights, strict=True
    ):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
