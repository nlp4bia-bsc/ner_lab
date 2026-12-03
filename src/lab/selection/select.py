"""The `selection.select_documents` task: the next batch of documents to annotate."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lab.core.io import DEFAULT_PARQUET_COMPRESSION, read_corpus, write_corpus
from lab.core.provenance import write_manifest
from lab.core.stratification import DEFAULT_RANDOM_STATE, parse_document_label_counts
from lab.selection.consensus import overlap_table, rank_table
from lab.selection.io import describe_source, read_pool, read_representations
from lab.selection.representations import Representation, compute_representations
from lab.selection.selectors import (
    SELECTORS,
    SELECTORS_WITHOUT_VECTORS,
    DocumentSet,
    Selector,
)
from lab.selection.settings import check_settings

SELECTED_FILENAME = "selected.parquet"
RANKING_FILENAME = "ranking.parquet"
OVERLAP_FILENAME = "overlap.parquet"
SELECTION_MANIFEST_FILENAME = "selection_manifest.json"


@dataclass(frozen=True)
class DocumentSelection:
    """What one selection produced: the batch, the ranking and overlap tables, and where they landed."""

    output_dir: Path
    doc_ids: tuple[str, ...]
    ranking: pd.DataFrame
    overlap: pd.DataFrame
    manifest: dict[str, Any]
    paths: dict[str, Path]

    def summary(self) -> str:
        """A one-line account: how many documents, from how many candidates, by which selectors."""
        counts = self.manifest["counts"]
        selectors = ", ".join(self.manifest["parameters"]["selectors"])

        return (
            f"{counts['selected']} of {counts['candidates']} candidates selected by {selectors}"
            f" ({counts['previous']} selected before)"
        )


def select_documents(
    corpus: pd.DataFrame | str | Path,
    output_dir: str | Path,
    selectors: Sequence[Selector],
    n_select: int,
    previous_selections: Sequence[str | Path] = (),
    representation: Representation | None = None,
    representation_kwargs: Mapping[str, Any] | None = None,
    representations_path: str | Path | None = None,
    selector_kwargs: Mapping[str, Mapping[str, Any]] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DocumentSelection:
    """
    Choose the `n_select` documents of `corpus` to annotate next, by one selector or several.

    `corpus` is the whole pool as a corpus frame or parquet, documents chosen in
    earlier rounds included. `previous_selections` are corpus parquets — earlier
    runs' `selected.parquet`, or the annotated documents back from annotators — whose
    `doc_id`s are taken out of the candidates and condition the selectors; each must
    be in `corpus`.

    Each of `selectors` orders the same candidates, with its own settings from
    `selector_kwargs`, keyed by selector. Their batches are combined by truncated
    Borda count: rank r of `n_select` earns `n_select` − r + 1 points, ties going to
    more selectors, then a better best rank, then corpus order. One selector is its
    own order. A consensus keeps no selector's set property, diversity included: it
    is where the criteria agree.

    Selectors other than `random` and `type_coverage` need one vector per document:
    `representation` with its `representation_kwargs` encodes the pool in this run,
    or `representations_path` reads what `encode_documents` wrote. `type_coverage`
    and the `entities` representation read `entities_json` as it is; selection never
    runs a model to produce entities. `random_state` seeds every selector and ALPS.

    `output_dir` receives `selected.parquet` (the batch as corpus rows, in rank
    order), `ranking.parquet` (every candidate), `overlap.parquet` (each pair of
    selectors' batches) and `selection_manifest.json`.
    """
    started = time.perf_counter()
    selectors = list(selectors)
    selector_kwargs = {name: dict(kwargs) for name, kwargs in (selector_kwargs or {}).items()}
    representation_kwargs = dict(representation_kwargs or {})
    previous_selections = _as_list(previous_selections)
    _check_arguments(
        selectors=selectors,
        n_select=n_select,
        selector_kwargs=selector_kwargs,
        representation=representation,
        representation_kwargs=representation_kwargs,
        representations_path=representations_path,
    )
    output_dir = Path(output_dir).resolve()

    documents_df = read_pool(corpus)
    doc_ids = documents_df["doc_id"].astype(str).tolist()
    previous_ids, previous_sources = read_previous_selections(previous_selections, doc_ids)
    is_previous = np.isin(doc_ids, list(previous_ids))
    candidate_ids = [doc_id for doc_id, chosen in zip(doc_ids, is_previous) if not chosen]

    if n_select > len(candidate_ids):
        raise ValueError(
            f"n_select is {n_select} but only {len(candidate_ids)} of {len(doc_ids)} documents "
            "are left after previous_selections; lower n_select."
        )

    vectors = resolve_vectors(
        documents_df,
        representation=representation,
        representation_kwargs=representation_kwargs,
        representations_path=representations_path,
        random_state=random_state,
    )
    labels, label_counts = parse_document_label_counts(documents_df)
    candidates = _document_set(vectors, label_counts, ~is_previous)
    previous = _document_set(vectors, label_counts, is_previous)

    results = {
        name: SELECTORS[name](
            candidates,
            previous,
            n_select,
            random_state=random_state,
            **selector_kwargs.get(name, {}),
        )
        for name in selectors
    }
    ranking = rank_table(candidate_ids, results, n_select)
    overlap = overlap_table(results)
    selected_ids = ranking.loc[ranking["selected"], "doc_id"].tolist()

    paths = _write_tables(documents_df, selected_ids, ranking, overlap, output_dir)
    manifest = {
        "output_dir": str(output_dir),
        "inputs": {
            "corpus": describe_source(corpus, len(documents_df)),
            "previous_selections": previous_sources,
            "representations": None
            if representations_path is None
            else describe_source(representations_path, len(vectors)),
        },
        "parameters": {
            "selectors": selectors,
            "n_select": n_select,
            "selector_kwargs": selector_kwargs,
            "representation": representation,
            "representation_kwargs": representation_kwargs,
            "random_state": random_state,
        },
        "counts": {
            "pool": len(doc_ids),
            "previous": len(previous_ids),
            "candidates": len(candidate_ids),
            "selected": len(selected_ids),
            "remaining": len(candidate_ids) - len(selected_ids),
        },
        "labels": labels,
        "diagnostics": {name: result.diagnostics for name, result in results.items()},
        "outputs": {name: str(path) for name, path in paths.items()},
        "duration_sec": round(time.perf_counter() - started, 3),
    }
    paths["selection_manifest"] = write_manifest(manifest, output_dir / SELECTION_MANIFEST_FILENAME)

    return DocumentSelection(
        output_dir=output_dir,
        doc_ids=tuple(selected_ids),
        ranking=ranking,
        overlap=overlap,
        manifest=manifest,
        paths=paths,
    )


def read_previous_selections(
    paths: list[str | Path], pool_ids: list[str]
) -> tuple[set[str], list[dict[str, Any]]]:
    """The `doc_id`s of the earlier rounds' corpora, each required to be in the pool, and their sources."""
    pool = set(pool_ids)
    previous_ids: set[str] = set()
    sources = []

    for path in paths:
        ids = read_corpus(path)["doc_id"].astype(str)
        sources.append(describe_source(path, len(ids)))
        unknown = sorted(set(ids) - pool)

        if unknown:
            raise ValueError(
                f"{path}: {len(unknown)} doc_id values are not in corpus, e.g. {unknown[:10]}; "
                "corpus must be the whole pool, previously selected documents included."
            )

        previous_ids.update(ids)

    return previous_ids, sources


def resolve_vectors(
    documents_df: pd.DataFrame,
    representation: Representation | None,
    representation_kwargs: Mapping[str, Any],
    representations_path: str | Path | None,
    random_state: int,
) -> np.ndarray | None:
    """
    One unit vector per pool document, encoded here or read back, or None without either.

    Vectors read from `representations_path` are matched to the pool by `doc_id`;
    every pool document must have one. Zero vectors stay zero.
    """
    if representation is not None:
        vectors = compute_representations(
            documents_df,
            representation=representation,
            representation_kwargs=representation_kwargs,
            random_state=random_state,
        )
    elif representations_path is not None:
        encoded_ids, matrix = read_representations(representations_path)
        position = {doc_id: index for index, doc_id in enumerate(encoded_ids)}
        doc_ids = documents_df["doc_id"].astype(str).tolist()
        missing = [doc_id for doc_id in doc_ids if doc_id not in position]

        if missing:
            raise ValueError(
                f"{representations_path} has no vector for {len(missing)} pool documents, "
                f"e.g. {missing[:10]}; run encode_documents on this corpus."
            )

        vectors = matrix[[position[doc_id] for doc_id in doc_ids]]
    else:
        return None

    norms = np.linalg.norm(vectors, axis=1, keepdims=True)

    return (vectors / np.clip(norms, 1e-12, None)).astype(np.float32)


def _check_arguments(
    selectors: list[str],
    n_select: int,
    selector_kwargs: dict[str, dict[str, Any]],
    representation: str | None,
    representation_kwargs: dict[str, Any],
    representations_path: str | Path | None,
) -> None:
    unknown = [name for name in selectors if name not in SELECTORS]

    if not selectors or unknown:
        raise ValueError(
            f"selectors must name at least one of {sorted(SELECTORS)}; got {selectors[:10]}."
        )

    if len(set(selectors)) < len(selectors):
        raise ValueError(f"selectors lists a selector twice: {selectors}.")

    if n_select < 1:
        raise ValueError(f"n_select must be at least 1, got {n_select}.")

    stray = sorted(set(selector_kwargs) - set(selectors))

    if stray:
        raise ValueError(f"selector_kwargs has settings for {stray}, which are not in selectors.")

    for name in selectors:
        check_settings(SELECTORS[name], selector_kwargs.get(name, {}), name, "selector_kwargs")

    if representation is not None and representations_path is not None:
        raise ValueError("Pass representation or representations_path, not both.")

    if representations_path is not None and representation_kwargs:
        raise ValueError(
            "representation_kwargs apply when encoding here; with representations_path "
            "they were fixed by encode_documents."
        )

    needs_vectors = [name for name in selectors if name not in SELECTORS_WITHOUT_VECTORS]

    if needs_vectors and representation is None and representations_path is None:
        raise ValueError(
            f"{needs_vectors} need document vectors; pass representation "
            "(with representation_kwargs) or representations_path."
        )


def _as_list(paths: Sequence[str | Path] | str | Path) -> list[str | Path]:
    return [paths] if isinstance(paths, (str, Path)) else list(paths)


def _document_set(
    vectors: np.ndarray | None, label_counts: np.ndarray, rows: np.ndarray
) -> DocumentSet:
    return DocumentSet(
        vectors=None if vectors is None else vectors[rows], label_counts=label_counts[rows]
    )


def _write_tables(
    documents_df: pd.DataFrame,
    selected_ids: list[str],
    ranking: pd.DataFrame,
    overlap: pd.DataFrame,
    output_dir: Path,
) -> dict[str, Path]:
    by_id = documents_df.set_index(documents_df["doc_id"].astype(str), drop=False)
    selected_df = by_id.loc[selected_ids].reset_index(drop=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "selected": write_corpus(selected_df, output_dir / SELECTED_FILENAME),
        "ranking": output_dir / RANKING_FILENAME,
        "overlap": output_dir / OVERLAP_FILENAME,
    }

    for table, name in ((ranking, "ranking"), (overlap, "overlap")):
        table.to_parquet(
            paths[name], engine="pyarrow", compression=DEFAULT_PARQUET_COMPRESSION, index=False
        )

    return paths
