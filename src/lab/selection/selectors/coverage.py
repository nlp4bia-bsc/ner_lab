"""Selectors that cover the pool's geometry: facility location, k-medoids and k-center."""

from __future__ import annotations

import heapq

import numpy as np

from lab.selection.selectors.documents import DocumentSet, SelectorResult

BLOCK_SIZE = 1024
SWAP_TOLERANCE = 1e-12


def select_facility_location(
    candidates: DocumentSet, previous: DocumentSet, n: int, *, random_state: int
) -> SelectorResult:
    """
    Greedy facility location (Wei, Iyer & Bilmes, ICML 2015), conditioned on earlier rounds.

    Maximises Σᵢ maxⱼ s(i, j) over the candidates i, with s = (cos + 1) / 2 and j
    running over the batch and the previously selected documents, which count as
    already chosen. The order is the greedy one: largest coverage gain first, the
    first candidate on ties. Lazy greedy (Minoux 1978) gives the same batch without
    an n × n matrix, computing a similarity column only when a gain is re-checked.
    """
    vectors = candidates.require_vectors("facility_location")
    coverage = previous_similarity(vectors, previous.vectors)
    order, gains, coverage = greedy_facility_location(vectors, coverage, n)

    return SelectorResult(
        order=tuple(order),
        columns={"coverage": coverage, "gain": gains},
        diagnostics={"objective": float(coverage.sum())},
    )


def select_kmedoids(
    candidates: DocumentSet,
    previous: DocumentSet,
    n: int,
    *,
    random_state: int,
    max_swap_passes: int = 10,
) -> SelectorResult:
    """
    PAM k-medoids (Kaufman & Rousseeuw 1990) over cosine distance, earlier rounds fixed.

    Minimises Σᵢ minⱼ d(i, j) over the candidates i, d = 1 − cos, with the previously
    selected documents as medoids that never move. The build step is facility
    location's greedy, which minimises the same sum: without swaps the two pick the
    same batch. Up to `max_swap_passes` passes then make the single best improving
    swap of a medoid for a non-medoid. The swaps hold an n × n distance matrix
    (n² × 4 bytes) and cost O(k·n²) per pass for k = `n`, so on a large pool lower
    `max_swap_passes`, or use `facility_location`. The final medoids are ordered by
    how much the objective grows when each one alone is removed, largest first.
    """
    vectors = candidates.require_vectors("kmedoids")
    coverage = previous_similarity(vectors, previous.vectors)
    fixed = 2.0 * (1.0 - coverage)
    medoids, _, _ = greedy_facility_location(vectors, coverage, n)
    distance = cosine_distance(vectors, vectors)
    swaps = 0

    for _ in range(max_swap_passes):
        swap = _best_swap(distance, fixed, medoids)

        if swap is None:
            break

        position, replacement = swap
        medoids[position] = replacement
        swaps += 1

    nearest = np.minimum(fixed, distance[:, medoids].min(axis=1))
    contribution = _without_each(distance, fixed, medoids).sum(axis=0) - nearest.sum()
    importance = np.full(len(vectors), np.nan)
    importance[medoids] = contribution
    order = sorted(medoids, key=lambda index: (-importance[index], index))

    return SelectorResult(
        order=tuple(order),
        columns={"distance": nearest, "importance": importance},
        diagnostics={"objective": float(nearest.sum()), "swaps": swaps},
    )


def select_kcenter(
    candidates: DocumentSet, previous: DocumentSet, n: int, *, random_state: int
) -> SelectorResult:
    """
    Greedy farthest-first k-center, the core-set of Sener & Savarese (ICLR 2018).

    Each pick is the candidate farthest, in cosine distance, from everything chosen
    so far, the previously selected documents included; the order is the pick order.
    Without earlier rounds the first pick is the medoid, the candidate with the
    smallest total distance to the others, found as argmaxᵢ xᵢ·Σⱼ xⱼ. Distances are
    computed per pick, so no n × n matrix is held.
    """
    vectors = candidates.require_vectors("kcenter")
    at_selection = np.full(len(vectors), np.nan)

    if len(previous):
        nearest = 2.0 * (1.0 - previous_similarity(vectors, previous.vectors))
        order: list[int] = []
    else:
        seed = int(np.argmax(vectors @ vectors.sum(axis=0)))
        nearest = cosine_distance(vectors, vectors[[seed]])[:, 0]
        at_selection[seed] = nearest.mean()
        order = [seed]

    while len(order) < n:
        available = nearest.copy()
        available[order] = -np.inf
        index = int(np.argmax(available))
        at_selection[index] = nearest[index]
        order.append(index)
        nearest = np.minimum(nearest, cosine_distance(vectors, vectors[[index]])[:, 0])

    return SelectorResult(
        order=tuple(order),
        columns={"distance": nearest, "distance_at_selection": at_selection},
        diagnostics={"covering_radius": float(nearest.max())},
    )


def greedy_facility_location(
    vectors: np.ndarray, coverage: np.ndarray, n: int
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """
    Lazy-greedy facility location from an initial coverage: order, gains and final coverage.

    Each candidate's gain only shrinks as the batch grows, so a gain computed earlier
    bounds it from above; the top of a heap of bounds is re-checked, and taken when
    its fresh gain still leads. Ties go to the lower index, as plain greedy's would.
    """
    gains = np.full(len(vectors), np.nan)
    bounds = coverage_gains(vectors, coverage, np.arange(len(vectors)))
    heap = [(-bound, index) for index, bound in enumerate(bounds)]
    heapq.heapify(heap)
    order: list[int] = []

    while len(order) < n:
        _, index = heapq.heappop(heap)
        gain = coverage_gains(vectors, coverage, np.array([index]))[0]

        if heap and (-gain, index) > heap[0]:
            heapq.heappush(heap, (-gain, index))
            continue

        order.append(index)
        gains[index] = gain
        coverage = np.maximum(coverage, similarity(vectors, vectors[[index]])[:, 0])

    return order, gains, coverage


def coverage_gains(vectors: np.ndarray, coverage: np.ndarray, columns: np.ndarray) -> np.ndarray:
    """How much adding each of `columns` would raise Σᵢ coverageᵢ, computed in blocks."""
    gains = np.empty(len(columns))

    for start in range(0, len(columns), BLOCK_SIZE):
        block = columns[start : start + BLOCK_SIZE]
        raised = similarity(vectors, vectors[block]) - coverage[:, None]
        gains[start : start + BLOCK_SIZE] = np.maximum(raised, 0.0).sum(axis=0)

    return gains


def previous_similarity(vectors: np.ndarray, previous_vectors: np.ndarray) -> np.ndarray:
    """Each candidate's similarity to its nearest previously selected document, 0 for none."""
    nearest = np.zeros(len(vectors))

    for start in range(0, len(previous_vectors), BLOCK_SIZE):
        block = previous_vectors[start : start + BLOCK_SIZE]
        nearest = np.maximum(nearest, similarity(vectors, block).max(axis=1))

    return nearest


def similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cosine similarity of unit vectors mapped to [0, 1], (cos + 1) / 2."""
    return np.clip((left @ right.T + 1.0) / 2.0, 0.0, 1.0)


def cosine_distance(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Cosine distance of unit vectors, 1 − cos, in [0, 2]."""
    return np.clip(1.0 - left @ right.T, 0.0, 2.0)


def _without_each(distance: np.ndarray, fixed: np.ndarray, medoids: list[int]) -> np.ndarray:
    to_medoids = distance[:, medoids]

    if len(medoids) == 1:
        return fixed[:, None]

    closest_two = np.partition(to_medoids, 1, axis=1)[:, :2]
    is_nearest = np.arange(len(medoids))[None, :] == to_medoids.argmin(axis=1)[:, None]
    without = np.where(is_nearest, closest_two[:, 1:2], closest_two[:, 0:1])

    return np.minimum(without, fixed[:, None])


def _best_swap(
    distance: np.ndarray, fixed: np.ndarray, medoids: list[int]
) -> tuple[int, int] | None:
    current = np.minimum(fixed, distance[:, medoids].min(axis=1)).sum()
    without = _without_each(distance, fixed, medoids)
    costs = np.empty((len(medoids), len(distance)))

    for position in range(len(medoids)):
        for start in range(0, len(distance), BLOCK_SIZE):
            block = distance[:, start : start + BLOCK_SIZE]
            costs[position, start : start + BLOCK_SIZE] = np.minimum(
                block, without[:, position : position + 1]
            ).sum(axis=0)

    costs[:, medoids] = np.inf
    position, replacement = np.unravel_index(np.argmin(costs), costs.shape)

    if costs[position, replacement] + SWAP_TOLERANCE >= current:
        return None

    return int(position), int(replacement)
