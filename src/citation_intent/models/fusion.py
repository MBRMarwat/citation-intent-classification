"""Fair SciBERT baseline, simple concatenation, and residual gated fusion."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from huggingface_hub import snapshot_download
from torch import nn
from transformers import AutoConfig, AutoModel


@dataclass(slots=True)
class ModelOutput:
    logits: torch.Tensor
    gate: torch.Tensor | None = None
    text_representation: torch.Tensor | None = None
    explicit_representation: torch.Tensor | None = None


class CitationIntentModel(nn.Module):
    """One encoder with condition-specific fusion; all other capacity is held fixed."""

    VALID_FUSIONS = {"none", "concat", "gated"}

    def __init__(
        self,
        checkpoint: str,
        *,
        num_labels: int,
        fusion: str,
        explicit_dim: int = 8,
        explicit_hidden_dim: int = 128,
        dropout: float = 0.1,
        local_files_only: bool = False,
        use_safetensors: bool = False,
        weights_revision: str | None = None,
        gradient_checkpointing: bool = True,
    ) -> None:
        super().__init__()
        if fusion not in self.VALID_FUSIONS:
            raise ValueError(f"Unknown fusion {fusion!r}; choose from {sorted(self.VALID_FUSIONS)}")
        self.fusion = fusion
        model_source = checkpoint
        encoder_config = None
        if use_safetensors:
            if not weights_revision:
                raise ValueError(
                    "weights_revision is required when use_safetensors=true so the "
                    "exact safe checkpoint is reproducible."
                )
            # SciBERT's main revision contains only a legacy PyTorch .bin.  Resolve
            # the Hugging Face safetensors conversion snapshot explicitly, while
            # retaining the original model configuration from the main revision.
            try:
                encoder_config = AutoConfig.from_pretrained(
                    checkpoint, local_files_only=True
                )
            except OSError:
                if local_files_only:
                    raise
                encoder_config = AutoConfig.from_pretrained(checkpoint)
            try:
                model_source = snapshot_download(
                    checkpoint,
                    revision=weights_revision,
                    allow_patterns=["*.safetensors", "*.safetensors.index.json"],
                    local_files_only=True,
                )
            except OSError:
                if local_files_only:
                    raise
                model_source = snapshot_download(
                    checkpoint,
                    revision=weights_revision,
                    allow_patterns=["*.safetensors", "*.safetensors.index.json"],
                )
        self.encoder = AutoModel.from_pretrained(
            model_source,
            config=encoder_config,
            use_safetensors=use_safetensors,
            local_files_only=local_files_only,
        )
        if gradient_checkpointing:
            self.encoder.gradient_checkpointing_enable()
        hidden_size = int(self.encoder.config.hidden_size)
        self.dropout = nn.Dropout(dropout)
        if fusion == "none":
            self.explicit_projection = None
            self.gate_layer = None
            self.classifier = nn.Linear(hidden_size, num_labels)
        elif fusion == "concat":
            self.explicit_projection = nn.Sequential(
                nn.LayerNorm(explicit_dim),
                nn.Linear(explicit_dim, explicit_hidden_dim, bias=False),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.gate_layer = None
            self.classifier = nn.Linear(hidden_size + explicit_hidden_dim, num_labels)
        else:
            self.explicit_projection = nn.Sequential(
                nn.LayerNorm(explicit_dim),
                nn.Linear(explicit_dim, hidden_size, bias=False),
                nn.GELU(),
                nn.Dropout(dropout),
            )
            self.gate_layer = nn.Linear(hidden_size * 2, hidden_size)
            self.fusion_norm = nn.LayerNorm(hidden_size)
            self.classifier = nn.Linear(hidden_size, num_labels)

    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        explicit_features: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
    ) -> ModelOutput:
        encoder_inputs = {"input_ids": input_ids, "attention_mask": attention_mask}
        if token_type_ids is not None:
            encoder_inputs["token_type_ids"] = token_type_ids
        encoded = self.encoder(**encoder_inputs)
        text = encoded.last_hidden_state[:, 0, :]
        return self.classify_representations(text, explicit_features)

    def classify_representations(
        self,
        text: torch.Tensor,
        explicit_features: torch.Tensor | None = None,
    ) -> ModelOutput:
        """Classify a fixed text representation, enabling explicit-feature attribution."""

        if self.fusion == "none":
            logits = self.classifier(self.dropout(text))
            return ModelOutput(logits=logits, text_representation=text)
        if explicit_features is None:
            raise ValueError(f"Fusion={self.fusion!r} requires explicit_features.")
        assert self.explicit_projection is not None
        explicit = self.explicit_projection(explicit_features)
        if self.fusion == "concat":
            fused = torch.cat((text, explicit), dim=-1)
            logits = self.classifier(self.dropout(fused))
            return ModelOutput(
                logits=logits,
                text_representation=text,
                explicit_representation=explicit,
            )
        assert self.gate_layer is not None
        gate = torch.sigmoid(self.gate_layer(torch.cat((text, explicit), dim=-1)))
        fused = self.fusion_norm(text + gate * explicit)
        logits = self.classifier(self.dropout(fused))
        return ModelOutput(
            logits=logits,
            gate=gate,
            text_representation=text,
            explicit_representation=explicit,
        )

