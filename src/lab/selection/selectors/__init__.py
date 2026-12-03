"""The selectors: each orders candidate documents, given the documents selected before."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

from lab.selection.selectors.baseline import select_random
from lab.selection.selectors.clusters import select_kmeans, select_typiclust
from lab.selection.selectors.coverage import (
    select_facility_location,
    select_kcenter,
    select_kmedoids,
)
from lab.selection.selectors.documents import DocumentSet, SelectorResult
from lab.selection.selectors.entities import select_type_coverage

Selector = Literal[
    "random", "facility_location", "kmedoids", "kcenter", "typiclust", "kmeans", "type_coverage"
]

SELECTORS: dict[str, Callable[..., SelectorResult]] = {
    "random": select_random,
    "facility_location": select_facility_location,
    "kmedoids": select_kmedoids,
    "kcenter": select_kcenter,
    "typiclust": select_typiclust,
    "kmeans": select_kmeans,
    "type_coverage": select_type_coverage,
}

SELECTORS_WITHOUT_VECTORS = ("random", "type_coverage")

__all__ = ["SELECTORS", "SELECTORS_WITHOUT_VECTORS", "DocumentSet", "Selector", "SelectorResult"]
