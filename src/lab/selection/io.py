"""Reading the pool and earlier selections, and reading and writing document vectors."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from lab.core.corpus import validate_corpus
from lab.core.io import DEFAULT_PARQUET_COMPRESSION, read_corpus
from lab.core.provenance import file_sha256

REPRESENTATION_COLUMNS = ["doc_id", "embedding"]


def read_pool(source: pd.DataFrame | str | Path) -> pd.DataFrame:
    """A corpus frame or parquet, validated against the canonical schema."""
    if isinstance(source, pd.DataFrame):
        return validate_corpus(source)

    return read_corpus(source)


def describe_source(source: Any, rows: int) -> dict[str, Any]:
    """Where an input came from, for a manifest: its path and sha256 when it is a file."""
    path = Path(source).resolve() if isinstance(source, (str, Path)) else None

    return {
        "path": None if path is None else str(path),
        "sha256": file_sha256(path) if path is not None and path.is_file() else None,
        "rows": rows,
    }


def write_representations(doc_ids: list[str], matrix: np.ndarray, path: Path) -> Path:
    """Write one vector per document as a `doc_id | embedding` parquet."""
    representations_df = pd.DataFrame(
        {"doc_id": doc_ids, "embedding": [row.astype(np.float32) for row in matrix]}
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    representations_df.to_parquet(
        path, engine="pyarrow", compression=DEFAULT_PARQUET_COMPRESSION, index=False
    )

    return path


def read_representations(path: str | Path) -> tuple[list[str], np.ndarray]:
    """
    Read a `doc_id | embedding` parquet `encode_documents` wrote, as ids and a matrix.

    Raises when a column is missing, a `doc_id` repeats, the vectors differ in length
    or any value is not finite.
    """
    representations_df = pd.read_parquet(path)
    missing = sorted(set(REPRESENTATION_COLUMNS) - set(representations_df.columns))

    if missing:
        raise ValueError(f"{path}: missing columns {missing}; expected {REPRESENTATION_COLUMNS}.")

    doc_ids = representations_df["doc_id"].astype(str).tolist()
    repeated = representations_df.loc[representations_df["doc_id"].duplicated(), "doc_id"]

    if len(repeated):
        raise ValueError(f"{path}: repeated doc_id values {repeated.tolist()[:10]}.")

    lengths = {len(vector) for vector in representations_df["embedding"]}

    if len(lengths) > 1:
        raise ValueError(f"{path}: embeddings differ in length: {sorted(lengths)[:10]}.")

    matrix = np.vstack(representations_df["embedding"].to_numpy()).astype(np.float32)

    if not np.isfinite(matrix).all():
        raise ValueError(f"{path}: embeddings contain NaN or infinite values.")

    return doc_ids, matrix
