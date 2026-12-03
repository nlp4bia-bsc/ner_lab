"""What a selector receives and what it returns."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass(frozen=True)
class DocumentSet:
    """
    Documents as selectors see them: unit-length vectors and entity counts per label.

    `vectors` is None when the run has no representation, which only selectors
    that read no vectors accept. Label columns are the same for the candidates and
    the previously selected documents.
    """

    vectors: np.ndarray | None
    label_counts: np.ndarray

    def __len__(self) -> int:
        return len(self.label_counts)

    def require_vectors(self, selector: str) -> np.ndarray:
        """The vectors, or an error naming the selector that needs them."""
        if self.vectors is None:
            raise ValueError(
                f"Selector {selector!r} needs document vectors; pass representation "
                "or representations_path."
            )

        return self.vectors


@dataclass(frozen=True)
class SelectorResult:
    """
    One selector's batch: candidate indices in its order, best first.

    `columns` are per-candidate values worth keeping in the ranking table, and
    `diagnostics` the run-level values the manifest records.
    """

    order: tuple[int, ...]
    columns: dict[str, np.ndarray] = field(default_factory=dict)
    diagnostics: dict[str, Any] = field(default_factory=dict)
