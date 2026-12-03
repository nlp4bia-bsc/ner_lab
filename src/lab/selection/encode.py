"""The `selection.encode_documents` task: a corpus to one vector per document, written once."""

from __future__ import annotations

import time
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lab.core.provenance import file_sha256, write_manifest
from lab.core.stratification import DEFAULT_RANDOM_STATE
from lab.selection.io import describe_source, read_pool, write_representations
from lab.selection.representations import Representation, compute_representations

REPRESENTATIONS_FILENAME = "representations.parquet"
REPRESENTATIONS_MANIFEST_FILENAME = "representations_manifest.json"


@dataclass(frozen=True)
class DocumentRepresentations:
    """The vectors `encode_documents` wrote, in corpus order, and where they landed."""

    doc_ids: tuple[str, ...]
    matrix: np.ndarray
    path: Path
    manifest: dict[str, Any]


def encode_documents(
    corpus: pd.DataFrame | str | Path,
    output_dir: str | Path,
    representation: Representation,
    representation_kwargs: Mapping[str, Any] | None = None,
    random_state: int = DEFAULT_RANDOM_STATE,
) -> DocumentRepresentations:
    """
    Encode every document of `corpus` once, for `select_documents` to read back.

    `corpus` is a corpus frame or parquet; encode the whole pool, already selected
    documents included, since selectors place candidates relative to them.
    `representation` is `tfidf`, `transformer`, `alps` or `entities`, and
    `representation_kwargs` its own settings — `model` is required for `transformer`
    and `alps`. `random_state` seeds ALPS's token sampling.

    Run it where the model fits, typically on a GPU node, and pass the parquet to
    `select_documents` as `representations_path`, so every selection round reuses one
    encoding. `output_dir` receives `representations.parquet` (`doc_id | embedding`)
    and `representations_manifest.json`.
    """
    started = time.perf_counter()
    output_dir = Path(output_dir).resolve()
    documents_df = read_pool(corpus)
    representation_kwargs = dict(representation_kwargs or {})

    matrix = compute_representations(
        documents_df,
        representation=representation,
        representation_kwargs=representation_kwargs,
        random_state=random_state,
    )
    doc_ids = documents_df["doc_id"].astype(str).tolist()
    path = write_representations(doc_ids, matrix, output_dir / REPRESENTATIONS_FILENAME)

    manifest = {
        "output_dir": str(output_dir),
        "inputs": {"corpus": describe_source(corpus, len(documents_df))},
        "parameters": {
            "representation": representation,
            "representation_kwargs": representation_kwargs,
            "random_state": random_state,
        },
        "dimension": int(matrix.shape[1]),
        "outputs": {"representations": {"path": str(path), "sha256": file_sha256(path)}},
        "duration_sec": round(time.perf_counter() - started, 3),
    }
    write_manifest(manifest, output_dir / REPRESENTATIONS_MANIFEST_FILENAME)

    return DocumentRepresentations(
        doc_ids=tuple(doc_ids), matrix=matrix, path=path, manifest=manifest
    )
