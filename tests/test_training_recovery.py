from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from citation_intent.config import load_config
import citation_intent.training as training


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(10, 8)
        self.dropout = torch.nn.Dropout(0.2)
        self.head = torch.nn.Linear(8, 8)

    def forward(self, input_ids, attention_mask, explicit_features):
        return SimpleNamespace(logits=self.head(self.dropout(self.embedding(input_ids)[:, 0])))


def test_interrupted_training_matches_uninterrupted(tmp_path, monkeypatch):
    monkeypatch.setattr(training, "_device", lambda: torch.device("cpu"))
    config = load_config("configs/confirmatory/core.toml")
    config = replace(config, training=replace(
        config.training, gradient_accumulation_steps=2, mixed_precision=False, require_cuda=False,
    ))
    labels = np.arange(8)

    def execute(path=None):
        training._seed_everything(42)
        model = TinyModel()
        loader = training._loader(
            {"input_ids": torch.arange(8)[:, None], "attention_mask": torch.ones(8, 1)},
            labels, np.zeros((8, 8)), np.arange(8),
            batch_size=2, shuffle=True, seed=42, workers=0,
        )
        return training._train_epochs(
            model, loader, labels, config=config, loss_name="cross_entropy",
            epochs=2, validation_loader=None, checkpoint_path=path,
            checkpoint_signature="test", checkpoint_interval_seconds=0,
        )

    reference, reference_history, _ = execute()
    real_save = training.save_checkpoint

    def interrupted_save(path, payload):
        real_save(path, payload)
        raise RuntimeError("simulated power loss")

    monkeypatch.setattr(training, "save_checkpoint", interrupted_save)
    path = tmp_path / "recovery.pt"
    with pytest.raises(RuntimeError, match="simulated power loss"):
        execute(path)
    monkeypatch.setattr(training, "save_checkpoint", real_save)
    resumed, history, _ = execute(path)
    for key, value in reference.state_dict().items():
        assert torch.equal(value, resumed.state_dict()[key])
    assert reference_history == history
    finished, finished_history, _ = execute(path)
    assert history == finished_history
    for key, value in resumed.state_dict().items():
        assert torch.equal(value, finished.state_dict()[key])
