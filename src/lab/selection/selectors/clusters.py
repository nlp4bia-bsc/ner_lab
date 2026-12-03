"""Selectors that take documents from k-means clusters: TypiClust and nearest-to-centroid."""

from __future__ import annotations

from collections import Counter

import numpy as np

from lab.selection.selectors.coverage import cosine_distance
from lab.selection.selectors.documents import DocumentSet, SelectorResult

KMEANS_INITIALISATIONS = 20
TYPICALITY_EPSILON = 1e-8


def select_typiclust(
    candidates: DocumentSet,
    previous: DocumentSet,
    n: int,
    *,
    random_state: int,
    n_clusters: int | None = None,
    typicality_knn: int = 20,
) -> SelectorResult:
    """
    TypiClust (Hacohen, Dekel & Weinshall, ICML 2022), adapted to documents.

    k-means runs over the previously selected documents and the candidates together,
    with `n_clusters` defaulting to their count plus `n`. A document's typicality is
    1 / its mean cosine distance to its `typicality_knn` nearest neighbours in its
    cluster. Clusters are visited in turn — fewest previously selected documents
    first, then most remaining candidates, then the highest typicality left — and
    each visit takes the cluster's most typical remaining candidate; the order is
    the visiting order.
    """
    vectors = candidates.require_vectors("typiclust")
    pool = np.vstack([previous.vectors, vectors])
    labels, _ = fit_clusters(pool, len(previous) + n, n_clusters, random_state)
    typicality = _typicality(pool, labels, typicality_knn)[len(previous) :]
    candidate_labels = labels[len(previous) :]
    order = round_robin(
        candidate_labels, labels[: len(previous)], typicality, n, rank_clusters_by_preference=True
    )

    return SelectorResult(
        order=order,
        columns={"cluster": candidate_labels, "typicality": typicality},
        diagnostics={"n_clusters": int(labels.max()) + 1},
    )


def select_kmeans(
    candidates: DocumentSet,
    previous: DocumentSet,
    n: int,
    *,
    random_state: int,
    n_clusters: int | None = None,
) -> SelectorResult:
    """
    k-means, then the candidate nearest each centroid; with `representation: alps`, ALPS.

    ALPS (Yuan, Lin & Boyd-Graber, EMNLP 2020) is this selector over its surprisal
    vectors; over other vectors it is plain k-means sampling. Clustering and the
    visiting order are TypiClust's, with closeness to the centroid, in Euclidean
    distance, in place of typicality, except that clusters tied on what was taken and
    what is left go by label rather than by their best candidate, as ALPS did.
    """
    vectors = candidates.require_vectors("kmeans")
    pool = np.vstack([previous.vectors, vectors])
    labels, centers = fit_clusters(pool, len(previous) + n, n_clusters, random_state)
    candidate_labels = labels[len(previous) :]
    distance = np.linalg.norm(vectors - centers[candidate_labels], axis=1)
    order = round_robin(
        candidate_labels, labels[: len(previous)], -distance, n, rank_clusters_by_preference=False
    )

    return SelectorResult(
        order=order,
        columns={"cluster": candidate_labels, "centroid_distance": distance},
        diagnostics={"n_clusters": int(labels.max()) + 1},
    )


def fit_clusters(
    pool: np.ndarray, default_clusters: int, n_clusters: int | None, random_state: int
) -> tuple[np.ndarray, np.ndarray]:
    """k-means labels and centres over `pool`, at most one cluster per document."""
    from sklearn.cluster import KMeans

    if n_clusters is not None and n_clusters < 1:
        raise ValueError(f"n_clusters must be at least 1, got {n_clusters}.")

    clusters = min(n_clusters or default_clusters, len(pool))
    model = KMeans(n_clusters=clusters, random_state=random_state, n_init=KMEANS_INITIALISATIONS)
    labels = model.fit_predict(pool)

    return labels, model.cluster_centers_


def round_robin(
    candidate_labels: np.ndarray,
    previous_labels: np.ndarray,
    preference: np.ndarray,
    n: int,
    rank_clusters_by_preference: bool,
) -> tuple[int, ...]:
    """
    Visit clusters in turn, taking each one's most preferred remaining candidate.

    The next cluster has the fewest documents taken so far, earlier rounds included,
    then the most candidates left, then — with `rank_clusters_by_preference`, as
    TypiClust does — the most preferred candidate left, then the lowest label; within
    a cluster, ties go to the lower index.
    """
    taken = Counter(previous_labels.tolist())
    members = {
        int(cluster): sorted(
            np.flatnonzero(candidate_labels == cluster).tolist(),
            key=lambda index: (-preference[index], index),
        )
        for cluster in np.unique(candidate_labels)
    }
    order: list[int] = []

    while len(order) < n:
        cluster = min(
            (cluster for cluster, left in members.items() if left),
            key=lambda cluster: (
                taken[cluster],
                -len(members[cluster]),
                -preference[members[cluster][0]] if rank_clusters_by_preference else 0.0,
                cluster,
            ),
        )
        order.append(members[cluster].pop(0))
        taken[cluster] += 1

    return tuple(order)


def _typicality(pool: np.ndarray, labels: np.ndarray, knn: int) -> np.ndarray:
    typicality = np.ones(len(pool))

    for cluster in np.unique(labels):
        members = np.flatnonzero(labels == cluster)

        if len(members) == 1:
            continue

        distance = cosine_distance(pool[members], pool[members])
        np.fill_diagonal(distance, np.inf)
        neighbours = min(max(1, knn), len(members) - 1)
        nearest = np.partition(distance, neighbours - 1, axis=1)[:, :neighbours]
        typicality[members] = 1.0 / (nearest.mean(axis=1) + TYPICALITY_EPSILON)

    return typicality
