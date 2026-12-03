"""Representations from a pretrained language model: pooled encoder states and ALPS surprisal."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Any, Literal

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

Pooling = Literal["mean", "cls"]

POOLINGS = ("mean", "cls")


def encode_transformer(
    documents_df: pd.DataFrame,
    *,
    random_state: int,
    model: str,
    pooling: Pooling = "mean",
    max_length: int = 512,
    stride: int = 64,
    batch_size: int = 16,
    device: str | None = None,
) -> np.ndarray:
    """
    A Hugging Face encoder's pooled states, averaged over each document's windows.

    `model` is any encoder on the Hub or on disk — BioLORD-2023(-M) or MedCPT's
    article encoder among them — and needs a fast tokenizer. Each document is cut into
    windows of `max_length` tokens overlapping by `stride`, special tokens included, as
    the tokenizer's own overflow does. Each window is pooled — `mean` over its tokens,
    as sentence-transformers models such as BioLORD do, or the first token for `cls`,
    which MedCPT expects — and L2-normalised; a document is the mean of its windows
    weighted by their content tokens, L2-normalised. Windows of every document are
    batched together, shortest first. `device` defaults to CUDA when available.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    if pooling not in POOLINGS:
        raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}.")

    tokenizer = _load_tokenizer(AutoTokenizer, model, max_length)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    encoder = AutoModel.from_pretrained(model).to(device).eval()

    windows = tokenizer(
        documents_df["text"].tolist(),
        max_length=max_length,
        truncation=True,
        stride=stride,
        return_overflowing_tokens=True,
        return_special_tokens_mask=True,
    )
    owners = np.asarray(windows["overflow_to_sample_mapping"])
    content_tokens = np.array([mask.count(0) for mask in windows["special_tokens_mask"]])
    order = np.argsort([len(ids) for ids in windows["input_ids"]], kind="stable")
    pooled = np.zeros((len(owners), encoder.config.hidden_size), dtype=np.float32)

    for start in range(0, len(order), batch_size):
        rows = order[start : start + batch_size]
        batch = tokenizer.pad(
            {"input_ids": [windows["input_ids"][row] for row in rows]}, return_tensors="pt"
        ).to(device)

        with torch.inference_mode():
            hidden = encoder(**batch).last_hidden_state

        if pooling == "cls":
            vectors = hidden[:, 0]
        else:
            mask = batch["attention_mask"].unsqueeze(-1).to(hidden.dtype)
            vectors = (hidden * mask).sum(dim=1) / mask.sum(dim=1)

        pooled[rows] = torch.nn.functional.normalize(vectors, dim=1).float().cpu().numpy()

    weights = np.maximum(content_tokens, 1)
    sums = np.zeros((len(documents_df), pooled.shape[1]), dtype=np.float64)
    np.add.at(sums, owners, pooled * weights[:, None])

    return _l2_normalize(sums / np.bincount(owners, weights=weights)[:, None])


def encode_alps(
    documents_df: pd.DataFrame,
    *,
    random_state: int,
    model: str,
    max_length: int = 256,
    sample_fraction: float = 0.15,
    batch_size: int = 8,
    device: str | None = None,
) -> np.ndarray:
    """
    ALPS surprisal vectors (Yuan, Lin & Boyd-Graber, EMNLP 2020) from a masked LM.

    A document is its first `max_length` tokens, as in the paper; longer documents
    are truncated, with a warning that counts them. `sample_fraction` of its content
    tokens, drawn with `random_state`, are scored without masking: each one's
    cross-entropy under `model` goes in the vector at its token position, the rest
    stay 0, and the vector is L2-normalised. Positions are what the vector is indexed
    by, so a window past the first would add unrelated tokens' surprisal and is not
    used. `model` must be a masked language model with a fast tokenizer.
    """
    import torch
    from transformers import AutoModelForMaskedLM, AutoTokenizer

    if not 0.0 < sample_fraction <= 1.0:
        raise ValueError(f"sample_fraction must be in (0, 1], got {sample_fraction}.")

    tokenizer = _load_tokenizer(AutoTokenizer, model, max_length)
    tokenizer.padding_side = "right"
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    language_model = AutoModelForMaskedLM.from_pretrained(model).to(device).eval()

    windows = tokenizer(
        documents_df["text"].tolist(),
        max_length=max_length,
        truncation=True,
        return_overflowing_tokens=True,
        return_special_tokens_mask=True,
    )
    owners = np.asarray(windows["overflow_to_sample_mapping"])
    first_windows = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]])
    truncated = int((np.bincount(owners) > 1).sum())

    if truncated:
        warnings.warn(
            f"ALPS scored only the first {max_length} tokens of {truncated} of "
            f"{len(documents_df)} documents; raise max_length to see more of them.",
            stacklevel=2,
        )

    rng = np.random.default_rng(random_state)
    surprisal = np.zeros((len(documents_df), max_length), dtype=np.float32)

    for start in range(0, len(first_windows), batch_size):
        rows = first_windows[start : start + batch_size]
        batch = tokenizer.pad(
            {"input_ids": [windows["input_ids"][row] for row in rows]},
            padding="max_length",
            max_length=max_length,
            return_tensors="pt",
        ).to(device)

        with torch.inference_mode():
            logits = language_model(**batch).logits

        for offset, row in enumerate(rows):
            content = np.flatnonzero(np.asarray(windows["special_tokens_mask"][row]) == 0)

            if not len(content):
                continue

            count = max(1, round(sample_fraction * len(content)))
            sampled = np.sort(rng.choice(content, size=count, replace=False))
            positions = torch.as_tensor(sampled, device=device)
            losses = torch.nn.functional.cross_entropy(
                logits[offset, positions].float(),
                batch["input_ids"][offset, positions],
                reduction="none",
            )
            surprisal[start + offset, sampled] = losses.cpu().numpy()

    return _l2_normalize(surprisal)


def _load_tokenizer(auto_tokenizer: Any, model: str, max_length: int) -> PreTrainedTokenizerBase:
    tokenizer = auto_tokenizer.from_pretrained(model)

    if not tokenizer.is_fast:
        raise ValueError(f"{model!r} has no fast tokenizer; selection windows documents with one.")

    if max_length > tokenizer.model_max_length:
        raise ValueError(
            f"max_length {max_length} exceeds {model!r}'s {tokenizer.model_max_length} tokens; "
            "lower max_length in representation_kwargs."
        )

    return tokenizer


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)

    return (matrix / np.clip(norms, 1e-12, None)).astype(np.float32)
