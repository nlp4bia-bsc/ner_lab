"""Combining selectors: truncated Borda over their batches, and how much the batches overlap."""

from __future__ import annotations

from collections.abc import Mapping
from itertools import product

import numpy as np
import pandas as pd

from lab.selection.selectors import SelectorResult


def rank_table(
    candidate_ids: list[str], results: Mapping[str, SelectorResult], n: int
) -> pd.DataFrame:
    """
    Every candidate's ranks under each selector and their truncated-Borda aggregate.

    In a selector's batch of `n`, rank r earns n − r + 1 points and a candidate
    outside it 0. The table is sorted by points, then by how many selectors chose the
    candidate (`votes`), then by its best rank, then by corpus order; the first `n`
    rows are `selected`, `rank` 1 to `n`. With one selector this is that selector's
    own order. Each selector contributes `<selector>_rank` and its own columns as
    `<selector>_<column>`.
    """
    ranks = {name: _ranks(result, len(candidate_ids)) for name, result in results.items()}
    stacked = np.column_stack(list(ranks.values()))
    points = np.nansum(n + 1 - stacked, axis=1)
    votes = np.isfinite(stacked).sum(axis=1)
    best_rank = np.fmin.reduce(stacked, axis=1)
    order = np.lexsort(
        (np.arange(len(candidate_ids)), np.nan_to_num(best_rank, nan=np.inf), -votes, -points)
    )

    table = pd.DataFrame(
        {
            "doc_id": candidate_ids,
            "selected": False,
            "rank": pd.array([pd.NA] * len(candidate_ids), dtype="Int64"),
            "points": points.astype(int),
            "votes": votes,
            "best_rank": pd.array(_as_integers(best_rank), dtype="Int64"),
        }
    )
    table.loc[order[:n], "selected"] = True
    table.loc[order[:n], "rank"] = np.arange(1, n + 1)

    for name, result in results.items():
        table[f"{name}_rank"] = pd.array(_as_integers(ranks[name]), dtype="Int64")

        for column, values in result.columns.items():
            table[f"{name}_{column}"] = values

    return table.iloc[order].reset_index(drop=True)


def overlap_table(results: Mapping[str, SelectorResult]) -> pd.DataFrame:
    """Every ordered pair of selectors' batches: shared documents, union and Jaccard."""
    batches = {name: set(result.order) for name, result in results.items()}
    rows = []

    for first, second in product(batches, repeat=2):
        shared = len(batches[first] & batches[second])
        union = len(batches[first] | batches[second])
        rows.append(
            {
                "selector": first,
                "other": second,
                "shared": shared,
                "union": union,
                "jaccard": shared / union,
            }
        )

    return pd.DataFrame(rows)


def _ranks(result: SelectorResult, n_candidates: int) -> np.ndarray:
    ranks = np.full(n_candidates, np.nan)
    ranks[list(result.order)] = np.arange(1, len(result.order) + 1)

    return ranks


def _as_integers(values: np.ndarray) -> list[int | None]:
    return [None if np.isnan(value) else int(value) for value in values]
