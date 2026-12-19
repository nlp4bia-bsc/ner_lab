"""Building a token-classification model from a name or from your own factory."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from transformers import AutoModel, AutoModelForTokenClassification

from lab.ner.models.lab_ner import LabNerCRFConfig, LabNerCRFForTokenClassification
from lab.ner.models.lab_ner.bio import normalize_id2label, normalize_label2id
from lab.ner.models.lab_ner.modeling_lab_ner import without_pooler

Architecture = Callable[..., Any]

BUILTIN_ARCHITECTURES = ("linear", "crf")


def build_model(
    base_model: str,
    label2id: dict,
    id2label: dict,
    architecture: str | Architecture = "linear",
    **architecture_kwargs: Any,
):
    """
    Build a token-classification model over a pretrained base model.

    `architecture` is `"linear"` (a linear head over the encoder), `"crf"`, or any
    callable taking `(base_model, label2id, id2label, **kwargs)` and returning a
    model whose `forward` accepts `input_ids`/`attention_mask`/`labels` and returns
    an object with `loss` and `logits`.

    Pass `label2id` and `id2label` from the `Encoder`'s vocabulary, so the label
    ids the model is configured with are the ones the rows were encoded against.
    """
    label2id = normalize_label2id(label2id)
    id2label = normalize_id2label(id2label)

    if callable(architecture):
        return architecture(base_model, label2id, id2label, **architecture_kwargs)

    if architecture not in BUILTIN_ARCHITECTURES:
        raise ValueError(
            f"Unknown architecture {architecture!r}; expected one of {BUILTIN_ARCHITECTURES} "
            "or a callable."
        )

    if architecture == "crf":
        return build_crf_model(base_model, label2id, id2label, **architecture_kwargs)

    return build_linear_model(base_model, label2id, id2label, **architecture_kwargs)


def build_linear_model(base_model: str, label2id: dict, id2label: dict, **kwargs: Any):
    """
    A pretrained encoder with the stock `AutoModelForTokenClassification` head.

    The weights load in float32 whatever dtype the checkpoint was saved in. transformers v5
    otherwise loads a checkpoint in its stored dtype, and an fp16 checkpoint such as
    mdeberta-v3-base would then train with fp16 parameters: AdamW's state underflows and
    the first step turns every weight NaN. Mixed precision is the Trainer's job, applied
    over float32 weights.
    """
    return AutoModelForTokenClassification.from_pretrained(
        base_model,
        dtype=torch.float32,
        num_labels=len(label2id),
        label2id=normalize_label2id(label2id),
        id2label=normalize_id2label(id2label),
        **kwargs,
    )


def build_crf_model(
    base_model: str,
    label2id: dict,
    id2label: dict,
    dropout: float = 0.1,
    constrain_transitions: bool = True,
) -> LabNerCRFForTokenClassification:
    """
    A pretrained encoder with a linear emission layer and a CRF over BIO tags, to train.

    The model is built from its configuration, then the pretrained encoder at
    `base_model` takes the place of the randomly initialised one, so it trains from
    the checkpoint's weights while saving and loading stay transformers' own. The
    encoder loads in float32, as `build_linear_model` explains.
    """
    backbone = load_backbone(base_model)
    config = LabNerCRFConfig(
        backbone_config=backbone.config,
        label2id=normalize_label2id(label2id),
        id2label=normalize_id2label(id2label),
        classifier_dropout=dropout,
        constrain_transitions=constrain_transitions,
    )

    model = LabNerCRFForTokenClassification(config)
    model.backbone = backbone

    return model


def load_backbone(base_model: str):
    """The pretrained encoder at `base_model`, without a head or pooler, in float32."""
    return without_pooler(AutoModel.from_pretrained, base_model, dtype=torch.float32)


def architecture_name(architecture: str | Architecture) -> str:
    """A recordable name for a builtin architecture or a user-supplied callable."""
    if isinstance(architecture, str):
        return architecture

    return getattr(architecture, "__name__", type(architecture).__name__)
