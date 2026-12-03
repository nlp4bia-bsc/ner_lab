"""Selecting by the entities documents already carry: coverage of entity types."""

from __future__ import annotations

import warnings

import numpy as np

from lab.selection.selectors.documents import DocumentSet, SelectorResult


def select_type_coverage(
    candidates: DocumentSet, previous: DocumentSet, n: int, *, random_state: int
) -> SelectorResult:
    """
    Greedy coverage of entity types with diminishing returns, conditioned on earlier rounds.

    Maximises Σ over labels of log(1 + entities of that label in the selection), the
    previously selected documents counted from the start, so a label's next entity is
    worth less the more of it the selection already has, and rare labels are drawn
    in. Every label weighs the same. The order is the greedy one: largest gain first,
    the first candidate on ties. The entities are whatever `entities_json` holds —
    gold, a dictionary's or a model's predictions; predicted entities cover only the
    labels the model predicts.

    A candidate without entities gains nothing, so when `n` is larger than the
    candidates with entities the batch is filled in corpus order, with a warning;
    when no candidate has entities it raises.
    """
    counts = candidates.label_counts.astype(np.float64)
    with_entities = int((counts.sum(axis=1) > 0).sum())

    if not with_entities:
        raise ValueError(
            "type_coverage found no entities in any candidate's entities_json; "
            "pass a corpus with entities (gold, a dictionary's or predictions), "
            "or choose another selector."
        )

    if n > with_entities:
        warnings.warn(
            f"type_coverage: only {with_entities} of {len(candidates)} candidates have "
            f"entities; the other {n - with_entities} of the {n} documents follow corpus order.",
            stacklevel=2,
        )

    covered = previous.label_counts.sum(axis=0).astype(np.float64)
    gains = np.full(len(candidates), np.nan)
    available = np.ones(len(candidates), dtype=bool)
    order: list[int] = []

    while len(order) < n:
        step = (np.log1p(covered + counts) - np.log1p(covered)).sum(axis=1)
        step[~available] = -np.inf
        index = int(np.argmax(step))
        gains[index] = step[index]
        available[index] = False
        covered += counts[index]
        order.append(index)

    return SelectorResult(
        order=tuple(order),
        columns={"entities": counts.sum(axis=1), "gain": gains},
        diagnostics={"labels_covered": int((covered > 0).sum())},
    )
