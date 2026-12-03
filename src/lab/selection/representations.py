"""Document representations: one vector per document, from its text or its entities."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any, Literal

import numpy as np
import pandas as pd

from lab.core.segmentation import split_into_words
from lab.core.stratification import parse_document_label_counts
from lab.selection.language_models import encode_alps, encode_transformer
from lab.selection.settings import check_settings

Representation = Literal["tfidf", "transformer", "alps", "entities"]

REPRESENTATIONS = ("tfidf", "transformer", "alps", "entities")


def encode_tfidf(
    documents_df: pd.DataFrame,
    *,
    random_state: int,
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int | float = 1,
    max_df: int | float = 1.0,
    max_features: int | None = 10_000,
) -> np.ndarray:
    """
    Word n-gram TF-IDF over each whole document: sublinear term frequency, L2-normalised.

    No stop words and no language: the inverse document frequency already weighs down
    the words every document has, in any language. The matrix is dense, so it takes
    documents × `max_features` × 4 bytes; `max_features=None` keeps the whole
    vocabulary, which with bigrams can run to millions of columns.
    """
    from sklearn.feature_extraction.text import TfidfVectorizer

    vectorizer = TfidfVectorizer(
        ngram_range=tuple(ngram_range),
        min_df=min_df,
        max_df=max_df,
        max_features=max_features,
        sublinear_tf=True,
    )

    return vectorizer.fit_transform(documents_df["text"]).toarray().astype(np.float32)


def encode_entities(documents_df: pd.DataFrame, *, random_state: int) -> np.ndarray:
    """
    Each document's entities per 100 words, one column per label, plus `no_entities`.

    Labels are those of `entities_json`, sorted; words are UAX #29 words. A document
    without entities gets 1 in the last column and 0 elsewhere, so every such document
    shares one profile rather than a zero vector, which would sit at the largest
    cosine distance from every other document. The entities are read as they are:
    gold, a dictionary's or a model's predictions.
    """
    _, counts = parse_document_label_counts(documents_df)
    words = np.array([max(len(split_into_words(text)), 1) for text in documents_df["text"]])
    no_entities = counts.sum(axis=1) == 0

    return np.column_stack([100.0 * counts / words[:, None], no_entities]).astype(np.float32)


ENCODERS: dict[str, Callable[..., np.ndarray]] = {
    "tfidf": encode_tfidf,
    "transformer": encode_transformer,
    "alps": encode_alps,
    "entities": encode_entities,
}


def compute_representations(
    documents_df: pd.DataFrame,
    representation: Representation,
    representation_kwargs: Mapping[str, Any],
    random_state: int,
) -> np.ndarray:
    """One vector per document of `documents_df`, in its order, from `representation`."""
    if representation not in REPRESENTATIONS:
        raise ValueError(
            f"Unknown representation {representation!r}; choose one of {REPRESENTATIONS}."
        )

    encoder = ENCODERS[representation]
    check_settings(encoder, representation_kwargs, representation, "representation_kwargs")

    return encoder(documents_df, random_state=random_state, **representation_kwargs)
