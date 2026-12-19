"""Turning a corpus into model-ready training rows."""

from __future__ import annotations

import json
import multiprocessing
import os
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from itertools import chain, islice
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import pandas as pd
import pyarrow.parquet as pq

from lab.core.segmentation import (
    merge_sentences_crossing_entities,
    sentence_token_ranges,
    tokenize_document,
)
from lab.core.sentences import describe_sentence_segmenter, split_into_sentences
from lab.ner.encoding.overlaps import OverlapPolicy, resolve_entities
from lab.ner.encoding.rows import build_row, compute_max_content_length, special_token_template
from lab.ner.encoding.tagging import build_label_vocabulary, label_window
from lab.ner.encoding.windowing import select_context_windows, select_greedy_windows

if TYPE_CHECKING:
    from transformers import PreTrainedTokenizerBase

WindowStrategy = Callable[[list[dict], list[dict], list[dict], str, int], list[dict]]

BUILTIN_STRATEGIES = ("greedy", "context")

MIN_DOCUMENTS_PER_WORKER = 8
DOCUMENTS_PER_TASK = 4


class PartitionEncoder(Protocol):
    """Anything `encode_partition` can encode with: an `Encoder`, or one built like it."""

    def encode_parquet(self, path: str | Path) -> pd.DataFrame: ...


class Encoder:
    """
    Encodes a corpus into one row per window, for one entity type and tokenizer.

    Configured once and reused across a split's partitions, so every partition
    shares the same `label2id` and token budget. Labels are used exactly as the
    corpus stores them; normalization is a corpus-build decision.

    `strategy` is `"greedy"`, `"context"`, or any callable taking
    `(sentence_ranges, tokens, entities, text, max_content_length)` and returning
    windows. A window carrying `core_token_start`/`core_token_end` has only that
    core labelled, with the flanks left as unlabelled context.

    `require_target_label` rejects a corpus in which `target_label` never occurs,
    which for training means a typo silently producing all-`O` rows. Inference
    turns it off: unannotated documents legitimately carry no entity at all.
    """

    def __init__(
        self,
        tokenizer: PreTrainedTokenizerBase,
        target_label: str,
        language: str,
        max_length: int = 256,
        overlap_policy: OverlapPolicy = "merge_same_label_then_keep_longest",
        strategy: str | WindowStrategy = "greedy",
        context_tokens: int | None = None,
        min_sentence_tokens: int = 4,
        documents_per_batch: int = 500,
        require_target_label: bool = True,
        workers: int | None = None,
    ) -> None:
        self.tokenizer = tokenizer
        self.target_label = target_label
        self.language = language
        self.max_length = max_length
        self.overlap_policy = overlap_policy
        self.strategy = strategy
        self.context_tokens = context_tokens
        self.min_sentence_tokens = min_sentence_tokens
        self.documents_per_batch = documents_per_batch
        self.require_target_label = require_target_label
        self.workers = workers

        self.prefix_ids, self.suffix_ids = special_token_template(tokenizer)
        self.max_content_length = compute_max_content_length(
            self.prefix_ids, self.suffix_ids, max_length
        )

        if self.max_content_length < 1:
            raise ValueError(
                f"max_length={max_length} leaves no room for content after this "
                f"tokenizer's {len(self.prefix_ids) + len(self.suffix_ids)} special tokens."
            )

        self.vocabulary = build_label_vocabulary(target_label)
        self.label2id = self.vocabulary["label2id"]
        self.id2label = self.vocabulary["id2label"]

        self._select_windows = resolve_window_strategy(
            strategy, context_tokens, min_sentence_tokens
        )

    def encode(self, corpus: pd.DataFrame) -> pd.DataFrame:
        """Encode an in-memory corpus into one row per window."""
        return self._encode(
            (row.doc_id, row.text, json.loads(row.entities_json))
            for row in corpus[["doc_id", "text", "entities_json"]].itertuples(index=False)
        )

    def encode_parquet(self, path: str | Path) -> pd.DataFrame:
        """Encode a corpus parquet, read `documents_per_batch` documents at a time."""
        return self._encode(read_parquet_documents(path, self.documents_per_batch))

    def encode_document(self, doc_id: str, text: str, entities: list[dict]) -> list[dict]:
        """Encode one document into its window rows."""
        entities = resolve_entities(doc_id, entities, text, self.overlap_policy)

        tokens, windows = window_document(
            text=text,
            entities=entities,
            tokenizer=self.tokenizer,
            language=self.language,
            select_windows=self._select_windows,
            max_content_length=self.max_content_length,
        )

        return [self._row(tokens, window, entities, doc_id) for window in windows]

    def _encode(self, documents: Iterable[tuple[str, str, list[dict]]]) -> pd.DataFrame:
        labels_seen: set[str] = set()

        def seen(documents):
            for document in documents:
                labels_seen.update(str(entity["label"]) for entity in document[2])
                yield document

        rows = [row for rows in encode_documents(self, seen(documents)) for row in rows]

        if self.require_target_label and self.target_label not in labels_seen:
            raise ValueError(
                f"target_label {self.target_label!r} does not occur in this corpus. "
                f"Labels present: {sorted(labels_seen) or 'none'}."
            )

        return pd.DataFrame(rows)

    def _row(self, tokens: list[dict], window: dict, entities: list[dict], doc_id: str) -> dict:
        labelled = label_window(tokens, window, entities, self.target_label)

        row = build_row(labelled, self.label2id, self.prefix_ids, self.suffix_ids)
        row["doc_id"] = doc_id
        row["window_start"] = window["start"]
        row["window_end"] = window["end"]

        return row


def resolve_window_strategy(
    strategy: str | WindowStrategy,
    context_tokens: int | None = None,
    min_sentence_tokens: int = 4,
) -> WindowStrategy:
    """
    The window-selecting callable a strategy name stands for, its settings bound.

    A callable is returned as it is. `context_tokens` is required by the context
    strategy and refused by the greedy one, so a setting that would do nothing raises.
    """
    if callable(strategy):
        return strategy

    if strategy not in BUILTIN_STRATEGIES:
        raise ValueError(
            f"Unknown strategy {strategy!r}; expected one of {BUILTIN_STRATEGIES} or a callable."
        )

    if strategy == "greedy":
        if context_tokens is not None:
            raise ValueError("context_tokens only applies when strategy='context'.")

        return select_greedy_windows

    if context_tokens is None:
        raise ValueError("context_tokens is required when strategy='context'.")

    return partial(
        select_context_windows,
        context_tokens=context_tokens,
        min_sentence_tokens=min_sentence_tokens,
    )


def window_document(
    text: str,
    entities: list[dict],
    tokenizer: PreTrainedTokenizerBase,
    language: str,
    select_windows: WindowStrategy,
    max_content_length: int,
) -> tuple[list[dict], list[dict]]:
    """
    Tokenize one document and cut it into windows, returning the tokens and the windows.

    Sentences an entity crosses are merged first, so no window boundary falls inside
    an entity. `entities` are the already-resolved ones the windows must respect.
    """
    sentences = split_into_sentences(text, language)
    sentences = merge_sentences_crossing_entities(sentences, entities, text)

    tokens = tokenize_document(text, tokenizer)
    ranges = sentence_token_ranges(sentences, tokens)

    return tokens, select_windows(ranges, tokens, entities, text, max_content_length)


def describe_encoder(encoder: Encoder) -> dict:
    """
    The settings that decide how an `Encoder` windows a corpus, as plain data.

    Recorded next to a saved model so inference can window its input exactly as
    training did. A custom `strategy` is recorded by name only — a callable is
    code, so `encoder_from_description` needs it handed back. The sentence segmenter is
    recorded for provenance only: rebuilding picks it from `language` again.
    """
    return {
        "target_label": encoder.target_label,
        "language": encoder.language,
        "sentence_segmenter": describe_sentence_segmenter(encoder.language),
        "max_length": encoder.max_length,
        "strategy": strategy_name(encoder.strategy),
        "context_tokens": encoder.context_tokens,
        "overlap_policy": encoder.overlap_policy,
        "min_sentence_tokens": encoder.min_sentence_tokens,
        "label2id": dict(encoder.label2id),
    }


def encoder_from_description(
    description: dict,
    tokenizer: PreTrainedTokenizerBase,
    strategy: str | WindowStrategy | None = None,
    **overrides: Any,
) -> Encoder:
    """
    Rebuild an `Encoder` from `describe_encoder`'s output.

    `label2id` is dropped: the vocabulary is derived from `target_label`, and
    rebuilding it is what proves the description and the model agree. Pass
    `strategy` when the description names a callable this library cannot import.
    """
    recorded = ("label2id", "sentence_segmenter")
    settings = {key: value for key, value in description.items() if key not in recorded}
    named = settings.pop("strategy", "greedy")

    if strategy is None and named not in BUILTIN_STRATEGIES:
        raise ValueError(
            f"strategy {named!r} is not one of {BUILTIN_STRATEGIES}, so it was a callable "
            "when this model was trained. Pass strategy= to supply it again."
        )

    return Encoder(
        tokenizer=tokenizer,
        strategy=strategy if strategy is not None else named,
        **{**settings, **overrides},
    )


def strategy_name(strategy: str | WindowStrategy) -> str:
    """A recordable name for a builtin strategy or a user-supplied callable."""
    if isinstance(strategy, str):
        return strategy

    return getattr(strategy, "__name__", type(strategy).__name__)


def encode_partition(
    encoder: PartitionEncoder,
    path_or_paths: Path | list[Path],
    cache: dict[str, pd.DataFrame] | None = None,
) -> pd.DataFrame:
    """
    Encode one partition, or concatenate several into one training frame.

    `cache` keeps each fold parquet's rows keyed by path, so a fold that is train
    in one rotation and validation in another is encoded once.
    """
    paths = path_or_paths if isinstance(path_or_paths, list) else [path_or_paths]
    frames = []

    for path in paths:
        key = str(path)

        if cache is None:
            frames.append(encoder.encode_parquet(path))
        else:
            if key not in cache:
                cache[key] = encoder.encode_parquet(path)

            frames.append(cache[key])

    if len(frames) == 1:
        return frames[0].reset_index(drop=True)

    return pd.concat(frames, ignore_index=True)


def read_parquet_documents(
    path: str | Path, documents_per_batch: int = 500
) -> Iterator[tuple[str, str, list[dict]]]:
    """
    Stream a corpus parquet as `(doc_id, text, entities)` triples.

    Read `documents_per_batch` documents at a time, so a large corpus is never fully loaded.
    """
    for batch in pq.ParquetFile(path).iter_batches(
        batch_size=documents_per_batch,
        columns=["doc_id", "text", "entities_json"],
    ):
        for document in batch.to_pylist():
            yield (
                document["doc_id"],
                document["text"],
                json.loads(document["entities_json"]),
            )


def available_cpus() -> int:
    """
    The CPUs this process may run on, from its affinity mask, which job schedulers and
    cpusets narrow; `os.cpu_count()` counts the machine's. A CPU quota is not reflected.
    """
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))

    return os.cpu_count() or 1


def encode_documents(
    encoder: Any, documents: Iterable[tuple[str, str, list[dict]]]
) -> Iterator[list[dict]]:
    """
    Each document's rows from `encoder.encode_document`, in document order.

    Sentence segmentation and tokenization run in Python, one document at a time, so the
    documents go to `encoder.workers` processes (every CPU this process may use when `None`)
    `DOCUMENTS_PER_TASK` at a time, which keeps a long document from holding up the rest;
    every text is queued at once. Fewer than `MIN_DOCUMENTS_PER_WORKER` documents per worker
    in the first `encoder.documents_per_batch`, `workers=1`, or a daemonic caller, which may
    not start processes, encode in this process.
    """
    documents = iter(documents)
    first = list(islice(documents, encoder.documents_per_batch))
    documents = chain(first, documents)
    workers = available_cpus() if encoder.workers is None else encoder.workers
    workers = min(workers, len(first) // MIN_DOCUMENTS_PER_WORKER)

    if multiprocessing.current_process().daemon:
        workers = 1

    if workers <= 1:
        yield from (encoder.encode_document(*document) for document in documents)
        return

    with ProcessPoolExecutor(workers, initializer=_set_worker_encoder, initargs=(encoder,)) as pool:
        yield from pool.map(_encode_in_worker, documents, chunksize=DOCUMENTS_PER_TASK)


_worker_encoder = None


def _set_worker_encoder(encoder: Any) -> None:
    global _worker_encoder
    _worker_encoder = encoder


def _encode_in_worker(document: tuple[str, str, list[dict]]) -> list[dict]:
    return _worker_encoder.encode_document(*document)
