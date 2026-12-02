from types import SimpleNamespace

import torch
from torch import nn

import citation_intent.models.fusion as fusion_module
from citation_intent.models import CitationIntentModel


class _FakeEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=12)
        self.embedding = nn.Embedding(20, 12)

    def gradient_checkpointing_enable(self) -> None:
        return None

    def forward(self, input_ids, attention_mask, token_type_ids=None):
        return SimpleNamespace(last_hidden_state=self.embedding(input_ids))


def test_gated_model_exposes_gate(monkeypatch) -> None:
    monkeypatch.setattr(
        fusion_module.AutoModel, "from_pretrained", lambda *args, **kwargs: _FakeEncoder()
    )
    model = CitationIntentModel("fake", num_labels=8, fusion="gated")
    output = model(
        input_ids=torch.ones((3, 5), dtype=torch.long),
        attention_mask=torch.ones((3, 5), dtype=torch.long),
        explicit_features=torch.zeros((3, 8)),
    )
    assert output.logits.shape == (3, 8)
    assert output.gate is not None and output.gate.shape == (3, 12)
    assert torch.all((output.gate >= 0) & (output.gate <= 1))
    assert torch.count_nonzero(output.explicit_representation) == 0


def test_safetensors_revision_is_resolved_before_loading(monkeypatch) -> None:
    calls = {}
    fake_config = SimpleNamespace(hidden_size=12)

    monkeypatch.setattr(
        fusion_module.AutoConfig,
        "from_pretrained",
        lambda *args, **kwargs: fake_config,
    )

    def fake_snapshot_download(*args, **kwargs):
        calls["snapshot"] = (args, kwargs)
        return "safe-snapshot"

    def fake_model_load(*args, **kwargs):
        calls["model"] = (args, kwargs)
        return _FakeEncoder()

    monkeypatch.setattr(fusion_module, "snapshot_download", fake_snapshot_download)
    monkeypatch.setattr(fusion_module.AutoModel, "from_pretrained", fake_model_load)

    CitationIntentModel(
        "fake",
        num_labels=8,
        fusion="none",
        use_safetensors=True,
        weights_revision="safe-commit",
    )

    assert calls["snapshot"][1]["revision"] == "safe-commit"
    assert calls["model"][0] == ("safe-snapshot",)
    assert calls["model"][1]["config"] is fake_config
    assert calls["model"][1]["use_safetensors"] is True

