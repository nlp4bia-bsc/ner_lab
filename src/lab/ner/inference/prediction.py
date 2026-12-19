"""Running a model over encoded rows and decoding the entities it predicts."""

from __future__ import annotations

import dataclasses
import tempfile

import numpy as np
import pandas as pd
import torch
from transformers import (
    PreTrainedTokenizerBase,
    Trainer,
    TrainingArguments,
)

from lab.ner.encoding.rows import IGNORE_INDEX
from lab.ner.evaluation.spans import predicted_spans, softmax
from lab.ner.inference.loading import resolve_device
from lab.ner.training.arguments import for_inference
from lab.ner.training.arguments import training_arguments as build_training_arguments
from lab.ner.training.collation import TokenClassificationCollator
from lab.ner.training.dataset import to_dataset
from lab.ner.training.trainer import MarginalCRFTrainer, resolve_trainer_class


def predict_logits(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    rows: pd.DataFrame,
    batch_size: int = 16,
    device: str = "auto",
    pad_to_multiple_of: int | None = 8,
    training_arguments: TrainingArguments | None = None,
    trainer_class: type[Trainer] | None = None,
) -> np.ndarray:
    """
    Run `model` over encoded rows and return one logit array, row by row.

    A CRF model goes through `CRFTrainer`, whose Viterbi paths come back
    re-encoded as one-hot logits, so both architectures reach decoding in the
    same shape. The arguments are forced to evaluate and save nothing —
    `Trainer` refuses to build otherwise when no eval dataset is passed.

    `device` reaches the built arguments rather than only the model: a `Trainer`
    places the model itself, so a model moved to the CPU by hand still runs on
    the GPU if the arguments allow it. Passing your own `training_arguments`
    makes them the authority, `device` included.

    Nothing is written: without `training_arguments`, the `output_dir` the
    Trainer insists on is a temporary directory that goes away with the call.
    """
    collator = TokenClassificationCollator(
        tokenizer=tokenizer, pad_to_multiple_of=pad_to_multiple_of
    )

    if training_arguments is not None:
        return _predict(model, tokenizer, rows, training_arguments, trainer_class, collator)

    on_cpu = resolve_device(device).type == "cpu"

    with tempfile.TemporaryDirectory() as temporary_dir:
        return _predict(
            model,
            tokenizer,
            rows,
            build_training_arguments(
                temporary_dir,
                per_device_eval_batch_size=batch_size,
                use_cpu=on_cpu,
            ),
            trainer_class,
            collator,
        )


def predict_tag_probabilities(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    rows: pd.DataFrame,
    batch_size: int = 16,
    device: str = "auto",
    pad_to_multiple_of: int | None = 8,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Run `model` over encoded rows and return its decisions and its tag probabilities.

    The decisions are logits whose argmax is the predicted tag, the shape
    `predict_logits` returns. A linear model's are its logits and its
    probabilities their softmax. A model exposing `marginals_from_emissions` —
    the CRF — decides by its Viterbi path, as one-hot logits, and its
    probabilities are its forward-backward marginals, each tag's probability
    given the whole window. The softmax of those one-hot logits is 1.0 on every
    chosen tag, which is why they cannot stand in for the probabilities.
    """
    has_marginals = hasattr(model, "marginals_from_emissions")
    predictions = predict_logits(
        model=model,
        tokenizer=tokenizer,
        rows=rows,
        batch_size=batch_size,
        device=device,
        pad_to_multiple_of=pad_to_multiple_of,
        trainer_class=MarginalCRFTrainer if has_marginals else None,
    ).astype(np.float32)

    if not has_marginals:
        return predictions, softmax(predictions)

    log_marginals, viterbi = np.split(predictions, 2, axis=-1)

    return viterbi, softmax(log_marginals)


def decode_spans(
    rows: pd.DataFrame,
    predictions: np.ndarray,
    tokenizer: PreTrainedTokenizerBase,
    id2label: dict,
    texts: dict[str, str] | None = None,
    min_score: float = 0.0,
    ignore_index: int = IGNORE_INDEX,
    probabilities: np.ndarray | None = None,
) -> pd.DataFrame:
    """
    Decode predictions into scored entity spans, dropping those below `min_score`.

    The same span reconstruction evaluation scores with, asked for the surface
    form and the confidence a prediction file needs and a metric does not.
    Scores are read from `probabilities` when given — a CRF's marginals, from
    `predict_tag_probabilities` — and from the softmax of `predictions` otherwise.
    """
    spans = predicted_spans(
        rows=rows,
        predictions=predictions,
        tokenizer=tokenizer,
        id2label=id2label,
        ignore_index=ignore_index,
        texts=texts or {},
        include_scores=True,
        probabilities=probabilities,
    )

    if min_score > 0:
        spans = spans[spans["score"] >= min_score].reset_index(drop=True)

    return spans


def _predict(
    model: torch.nn.Module,
    tokenizer: PreTrainedTokenizerBase,
    rows: pd.DataFrame,
    training_arguments: TrainingArguments,
    trainer_class: type[Trainer] | None,
    collator: TokenClassificationCollator,
) -> np.ndarray:
    arguments = {
        "model": model,
        "args": dataclasses.replace(
            for_inference(training_arguments), eval_do_concat_batches=False
        ),
        "data_collator": collator,
    }
    resolved = trainer_class or resolve_trainer_class(model)

    try:
        trainer = resolved(processing_class=tokenizer, **arguments)
    except TypeError:
        trainer = resolved(tokenizer=tokenizer, **arguments)

    batches = trainer.predict(to_dataset(rows)).predictions

    return _concatenate_batches(
        [batch[0] if isinstance(batch, tuple) else batch for batch in batches]
    )


def _concatenate_batches(batches: list[np.ndarray], padding_index: int = -100) -> np.ndarray:
    """
    One array from per-batch predictions, padded on the right to the widest batch.

    What `Trainer` returns when it concatenates the batches itself, but done once:
    concatenating after every batch on the device made the allocator cache every
    intermediate size, up to the whole GPU for a test set.
    """
    width = max(batch.shape[1] for batch in batches)
    shape = (sum(len(batch) for batch in batches), width, *batches[0].shape[2:])
    predictions = np.full(shape, padding_index, dtype=batches[0].dtype)
    start = 0

    for batch in batches:
        predictions[start : start + len(batch), : batch.shape[1]] = batch
        start += len(batch)

    return predictions
