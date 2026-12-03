"""The random baseline every other selector is measured against."""

from __future__ import annotations

import numpy as np

from lab.selection.selectors.documents import DocumentSet, SelectorResult


def select_random(
    candidates: DocumentSet, previous: DocumentSet, n: int, *, random_state: int
) -> SelectorResult:
    """
    Seeded random sampling: each candidate draws a priority, highest first.

    Reads neither vectors nor entities, and ignores earlier rounds beyond their
    removal from the candidates. The same `random_state` over the same candidates
    gives the same batch.
    """
    priority = np.random.default_rng(random_state).random(len(candidates))
    order = np.argsort(-priority, kind="stable")[:n]

    return SelectorResult(order=tuple(order.tolist()), columns={"priority": priority})
