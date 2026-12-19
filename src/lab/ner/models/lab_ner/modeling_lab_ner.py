"""The base every lab_ner model shares: a pretrained encoder built from its configuration."""

from __future__ import annotations

import torch.nn as nn
from transformers import AutoModel, PreTrainedModel

from .chain import ConstrainedChain
from .configuration_lab_ner import LabNerConfig


class LabNerPreTrainedModel(PreTrainedModel):
    """
    A pretrained encoder as `backbone`, built from `config.backbone_config`.

    Each architecture adds its head on top. Built from a configuration alone, the
    encoder's weights are random: `from_pretrained` fills them from a saved model, and
    a model about to be trained gets a pretrained encoder put in its place. The head's
    linear layer and the CRF scores start as PyTorch and the chain draw them; weights
    loaded from a checkpoint are left as loaded.
    """

    config_class = LabNerConfig
    base_model_prefix = "backbone"
    supports_gradient_checkpointing = True
    _keys_to_ignore_on_load_unexpected = [r"^backbone\.pooler\."]

    def __init__(self, config: LabNerConfig) -> None:
        super().__init__(config)

        self.backbone = without_pooler(AutoModel.from_config, config.backbone_config)

    def _init_weights(self, module: nn.Module) -> None:
        if isinstance(module, (nn.Linear, ConstrainedChain)):
            module.reset_parameters()


def without_pooler(build, *args, **kwargs):
    """
    The encoder `build` returns, without the pooler where it has one.

    Token classification reads only the last hidden states, so a pooler would hold weights
    no gradient reaches, which DDP refuses with `find_unused_parameters=False`. Encoders
    without the option are built as they are.
    """
    try:
        return build(*args, add_pooling_layer=False, **kwargs)
    except TypeError:
        return build(*args, **kwargs)
