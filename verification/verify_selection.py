"""Verify document selection: representations, selectors, rank aggregation, both tasks end to end."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import warnings
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))

from _harness import Checks, run
from fixtures import multitype_corpus

ROOT = Path(__file__).resolve().parent.parent
BRANCH = "feat/selection-&-analysis"
BRANCH_METHODS = "src/lab/selection/methods.py"


def unit(matrix: np.ndarray) -> np.ndarray:
    return (matrix / np.linalg.norm(matrix, axis=1, keepdims=True)).astype(np.float32)


def random_sets(seed: int, n_candidates: int = 50, n_previous: int = 3, dimension: int = 6):
    from lab.selection.selectors import DocumentSet

    rng = np.random.default_rng(seed)
    candidates = DocumentSet(
        unit(rng.normal(size=(n_candidates, dimension))), rng.poisson(0.6, (n_candidates, 4))
    )
    previous = DocumentSet(
        unit(rng.normal(size=(n_previous, dimension))).reshape(n_previous, dimension),
        rng.poisson(1.0, (n_previous, 4)),
    )

    return candidates, previous


def no_previous(candidates):
    from lab.selection.selectors import DocumentSet

    return DocumentSet(
        np.empty((0, candidates.vectors.shape[1]), dtype=np.float32),
        np.empty((0, candidates.label_counts.shape[1]), dtype=int),
    )


def check_representations(checks: Checks, corpus: pd.DataFrame) -> None:
    from sklearn.feature_extraction.text import TfidfVectorizer

    from lab.core.segmentation import split_into_words
    from lab.selection.representations import compute_representations

    tfidf = compute_representations(corpus, "tfidf", {}, random_state=0)
    direct = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, max_features=10_000)
    checks.check(
        "tfidf is one sublinear TF-IDF vector per whole document",
        np.allclose(tfidf, direct.fit_transform(corpus["text"]).toarray()),
    )
    checks.check(
        "tfidf rows are unit length", np.allclose(np.linalg.norm(tfidf, axis=1), 1.0, atol=1e-5)
    )
    checks.equal(
        "tfidf ngram_range from YAML is a list",
        compute_representations(corpus, "tfidf", {"ngram_range": [1, 1]}, 0).shape[0],
        len(corpus),
    )

    entities = compute_representations(corpus, "entities", {}, random_state=0)
    first = corpus.iloc[0]
    labels = sorted(
        {entity["label"] for row in corpus["entities_json"] for entity in json.loads(row)}
    )
    counts = [
        sum(entity["label"] == label for entity in json.loads(first["entities_json"]))
        for label in labels
    ]
    words = len(split_into_words(first["text"]))
    checks.check(
        "entities counts each label per 100 UAX #29 words",
        np.allclose(entities[0, :-1], [100.0 * count / words for count in counts]),
    )

    empty = corpus.iloc[:2].copy()
    empty["entities_json"] = "[]"
    empty["n_entities"] = 0
    profile = compute_representations(empty, "entities", {}, random_state=0)
    checks.equal(
        "a document without entities is the no_entities profile", profile.tolist(), [[1.0], [1.0]]
    )

    checks.raises(
        "an unknown representation setting raises with the allowed ones",
        ValueError,
        compute_representations,
        corpus,
        "tfidf",
        {"chunk_size": 350},
        0,
        match="takes ['max_df', 'max_features', 'min_df', 'ngram_range']",
    )
    checks.raises(
        "transformer without model raises",
        ValueError,
        compute_representations,
        corpus,
        "transformer",
        {},
        0,
        match="needs ['model']",
    )
    checks.raises(
        "an unknown representation raises",
        ValueError,
        compute_representations,
        corpus,
        "biolord",
        {},
        0,
        match="Unknown representation",
    )


def tiny_models(root: Path) -> tuple[Path, Path] | None:
    try:
        from transformers import AutoTokenizer, BertConfig, BertForMaskedLM, BertModel

        tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    except Exception:
        return None

    config = BertConfig(
        vocab_size=tokenizer.vocab_size,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        intermediate_size=64,
        max_position_embeddings=512,
    )
    paths = (root / "tiny-encoder", root / "tiny-mlm")

    for model_class, path in zip((BertModel, BertForMaskedLM), paths):
        model_class(config).save_pretrained(path)
        tokenizer.save_pretrained(path)

    return paths


def check_language_models(checks: Checks, corpus: pd.DataFrame, root: Path) -> None:
    if importlib.util.find_spec("torch") is None:
        checks.skip("language-model representations", "torch is not installed")
        return

    paths = tiny_models(root)

    if paths is None:
        checks.skip(
            "language-model representations", "the bert-base-uncased tokenizer is unavailable"
        )
        return

    import torch
    from transformers import AutoModel, AutoTokenizer

    from lab.selection.representations import compute_representations

    encoder_path, mlm_path = paths
    long_corpus = corpus.iloc[:6].copy()
    long_corpus.loc[long_corpus.index[0], "text"] = " ".join([long_corpus.iloc[0]["text"]] * 30)
    settings = {
        "model": str(encoder_path),
        "max_length": 64,
        "stride": 8,
        "batch_size": 4,
        "device": "cpu",
    }
    together = compute_representations(long_corpus, "transformer", settings, 0)
    alone = np.vstack(
        [
            compute_representations(long_corpus.iloc[[row]], "transformer", settings, 0)
            for row in range(6)
        ]
    )
    checks.check(
        "transformer vectors do not depend on what they are batched with",
        np.allclose(together, alone, atol=1e-5),
    )
    checks.check(
        "transformer vectors are unit length",
        np.allclose(np.linalg.norm(together, axis=1), 1.0, atol=1e-5),
    )

    tokenizer = AutoTokenizer.from_pretrained(encoder_path)
    model = AutoModel.from_pretrained(encoder_path).eval()
    short = long_corpus.iloc[1]["text"]
    encoded = tokenizer(short, return_tensors="pt", truncation=True, max_length=64)

    with torch.inference_mode():
        hidden = model(**encoded).last_hidden_state[0]

    expected = hidden.mean(dim=0)
    expected = (expected / expected.norm()).numpy()
    checks.check(
        "a one-window document is its mean-pooled window",
        np.allclose(together[1], expected, atol=1e-5),
    )

    cls = compute_representations(
        long_corpus.iloc[[1]], "transformer", {**settings, "pooling": "cls"}, 0
    )
    first_token = (hidden[0] / hidden[0].norm()).numpy()
    checks.check("cls pooling takes the first token", np.allclose(cls[0], first_token, atol=1e-5))

    checks.raises(
        "max_length beyond the model raises",
        ValueError,
        compute_representations,
        long_corpus,
        "transformer",
        {"model": str(encoder_path), "max_length": 4096},
        0,
        match="exceeds",
    )

    alps_settings = {"model": str(mlm_path), "max_length": 32, "batch_size": 4, "device": "cpu"}

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        surprisal = compute_representations(long_corpus, "alps", alps_settings, 7)

    messages = [str(warning.message) for warning in caught if "ALPS scored" in str(warning.message)]
    truncated = sum(len(tokenizer(text)["input_ids"]) > 32 for text in long_corpus["text"])
    checks.check(
        "alps warns with the count of truncated documents",
        len(messages) == 1 and f"of {truncated} of 6 documents" in messages[0],
    )
    checks.equal("alps vectors are max_length wide", surprisal.shape, (6, 32))

    content = min(len(tokenizer(long_corpus.iloc[1]["text"])["input_ids"]), 32) - 2
    checks.equal(
        "alps scores sample_fraction of the content tokens",
        int((surprisal[1] != 0).sum()),
        max(1, round(0.15 * content)),
    )
    checks.check(
        "alps never scores the special tokens",
        surprisal[:, 0].max() == 0.0,
    )
    checks.check(
        "alps sampling is seeded by random_state",
        np.array_equal(surprisal, compute_representations(long_corpus, "alps", alps_settings, 7)),
    )


def plain_facility_location(vectors: np.ndarray, coverage: np.ndarray, n: int) -> list[int]:
    from lab.selection.selectors.coverage import similarity

    order: list[int] = []

    for _ in range(n):
        gains = [
            -np.inf
            if index in order
            else np.maximum(similarity(vectors, vectors[[index]])[:, 0] - coverage, 0).sum()
            for index in range(len(vectors))
        ]
        index = int(np.argmax(gains))
        order.append(index)
        coverage = np.maximum(coverage, similarity(vectors, vectors[[index]])[:, 0])

    return order


def check_selectors(checks: Checks) -> None:
    from lab.selection.selectors import SELECTORS
    from lab.selection.selectors.coverage import (
        cosine_distance,
        greedy_facility_location,
        previous_similarity,
    )

    lazy_matches = []
    build_matches = []
    local_optima = []
    seeds = []
    farthest_first = []

    for seed in range(8):
        candidates, previous = random_sets(seed)

        for earlier in (no_previous(candidates), previous):
            coverage = previous_similarity(candidates.vectors, earlier.vectors)
            lazy_matches.append(
                greedy_facility_location(candidates.vectors, coverage, 10)[0]
                == plain_facility_location(candidates.vectors, coverage, 10)
            )

            built = SELECTORS["kmedoids"](candidates, earlier, 6, random_state=0, max_swap_passes=0)
            facility = SELECTORS["facility_location"](candidates, earlier, 6, random_state=0)
            build_matches.append(set(built.order) == set(facility.order))

            swapped = list(SELECTORS["kmedoids"](candidates, earlier, 6, random_state=0).order)
            distance = cosine_distance(candidates.vectors, candidates.vectors)
            fixed = 2.0 * (1.0 - coverage)

            def cost(medoids: list[int]) -> float:
                return float(np.minimum(fixed, distance[:, medoids].min(axis=1)).sum())

            current = cost(swapped)
            local_optima.append(
                all(
                    cost(swapped[:position] + [new] + swapped[position + 1 :]) >= current - 1e-6
                    for position, new in product(range(6), range(len(distance)))
                    if new not in swapped
                )
            )

            centers = list(SELECTORS["kcenter"](candidates, earlier, 6, random_state=0).order)
            nearest = 2.0 * (1.0 - coverage) if len(earlier) else distance[:, centers[0]].copy()
            picks = [] if len(earlier) else [centers[0]]

            if not len(earlier):
                seeds.append(centers[0] == int(np.argmin(distance.sum(axis=1))))

            while len(picks) < 6:
                masked = nearest.copy()
                masked[picks] = -np.inf
                picks.append(int(np.argmax(masked)))
                nearest = np.minimum(nearest, distance[:, picks[-1]])

            farthest_first.append(picks == centers)

    checks.check("lazy-greedy facility location is plain greedy", all(lazy_matches))
    checks.check("k-medoids without swaps picks facility location's batch", all(build_matches))
    checks.check("k-medoids stops where no single swap lowers its cost", all(local_optima))
    checks.check("kcenter's first pick is the medoid", all(seeds))
    checks.check("kcenter is farthest-first from earlier rounds and picks", all(farthest_first))

    candidates, previous = random_sets(3)

    for name in ("typiclust", "kmeans"):
        result = SELECTORS[name](
            candidates, no_previous(candidates), 6, random_state=0, n_clusters=6
        )
        clusters = result.columns["cluster"][list(result.order)]
        checks.equal(
            f"{name} takes one candidate per cluster when clusters = n", len(set(clusters)), 6
        )

    result = SELECTORS["typiclust"](
        candidates, no_previous(candidates), 6, random_state=0, n_clusters=6
    )
    best_per_cluster = all(
        result.columns["typicality"][index]
        == result.columns["typicality"][
            result.columns["cluster"] == result.columns["cluster"][index]
        ].max()
        for index in result.order
    )
    checks.check("typiclust takes each cluster's most typical candidate", best_per_cluster)

    first = SELECTORS["random"](candidates, previous, 10, random_state=5).order
    checks.equal(
        "random is seeded",
        SELECTORS["random"](candidates, previous, 10, random_state=5).order,
        first,
    )
    checks.check(
        "random changes with random_state",
        SELECTORS["random"](candidates, previous, 10, random_state=6).order != first,
    )

    check_type_coverage(checks)


def check_type_coverage(checks: Checks) -> None:
    from lab.selection.selectors import SELECTORS, DocumentSet

    counts = np.array([[5, 0, 0], [4, 0, 0], [0, 1, 0], [0, 0, 1], [0, 0, 0], [3, 1, 0]])
    candidates = DocumentSet(None, counts)
    nothing = DocumentSet(None, np.zeros((0, 3), dtype=int))
    order = SELECTORS["type_coverage"](candidates, nothing, 3, random_state=0).order
    checks.equal("type_coverage gains less from each further entity of a label", order, (5, 0, 3))

    earlier = DocumentSet(None, np.array([[10, 0, 0]]))
    order = SELECTORS["type_coverage"](candidates, earlier, 2, random_state=0).order
    checks.equal("type_coverage counts earlier rounds from the start", order, (5, 3))

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        order = SELECTORS["type_coverage"](candidates, nothing, 6, random_state=0).order

    checks.check(
        "type_coverage warns when it fills with entity-less documents",
        any("only 5 of 6 candidates have entities" in str(warning.message) for warning in caught),
    )
    checks.equal("the fill is the entity-less document last", order[-1], 4)
    checks.raises(
        "type_coverage raises when no candidate has entities",
        ValueError,
        SELECTORS["type_coverage"],
        DocumentSet(None, np.zeros((3, 2), dtype=int)),
        nothing,
        2,
        random_state=0,
        match="no entities",
    )
    checks.raises(
        "a selector needing vectors raises without them",
        ValueError,
        SELECTORS["kcenter"],
        candidates,
        nothing,
        2,
        random_state=0,
        match="needs document vectors",
    )


def check_consensus(checks: Checks) -> None:
    from lab.selection.consensus import overlap_table, rank_table
    from lab.selection.selectors import SelectorResult

    ids = [f"d{index}" for index in range(6)]
    alone = rank_table(ids, {"a": SelectorResult(order=(4, 1, 2))}, 3)
    checks.equal(
        "one selector's ranking is its own order", alone["doc_id"].tolist()[:3], ["d4", "d1", "d2"]
    )
    checks.equal("its points run from n down to 1", alone["points"].tolist()[:3], [3, 2, 1])

    results = {
        "a": SelectorResult(order=(0, 1, 2)),
        "b": SelectorResult(order=(1, 0, 3)),
        "c": SelectorResult(order=(3, 4, 5)),
    }
    table = rank_table(ids, results, 3).set_index("doc_id")
    checks.equal(
        "points are the truncated Borda sum",
        table.loc[["d0", "d1", "d2", "d3", "d4", "d5"], "points"].tolist(),
        [5, 5, 1, 4, 2, 1],
    )
    checks.equal(
        "ties go to votes, then best rank, then corpus order",
        rank_table(ids, results, 3)["doc_id"].tolist(),
        ["d0", "d1", "d3", "d4", "d2", "d5"],
    )
    checks.equal(
        "the first n are selected, ranked 1..n",
        table.loc[["d0", "d1", "d3"], "rank"].tolist(),
        [1, 2, 3],
    )
    checks.check("a candidate no selector chose has no rank", pd.isna(table.loc["d2", "rank"]))
    checks.equal(
        "each selector's rank column",
        table.loc["d3", ["a_rank", "b_rank", "c_rank"]].tolist()[1:],
        [3, 1],
    )

    overlap = overlap_table(results).set_index(["selector", "other"])
    checks.equal("overlap counts shared documents", int(overlap.loc[("a", "b"), "shared"]), 2)
    checks.check("overlap is Jaccard", np.isclose(overlap.loc[("a", "b"), "jaccard"], 2 / 4))
    checks.check(
        "a selector overlaps itself fully", np.isclose(overlap.loc[("c", "c"), "jaccard"], 1.0)
    )


def check_select_documents(checks: Checks, corpus: pd.DataFrame, root: Path) -> None:
    from lab.core.io import read_corpus, write_corpus
    from lab.selection import encode_documents, select_documents

    pool_path = write_corpus(corpus, root / "pool.parquet")
    first = select_documents(pool_path, root / "round1", ["kcenter"], 5, representation="tfidf")
    selected = read_corpus(first.paths["selected"])
    checks.equal(
        "selected.parquet is the batch's corpus rows in rank order",
        tuple(selected["doc_id"]),
        first.doc_ids,
    )

    second = select_documents(
        pool_path,
        root / "round2",
        ["kcenter", "facility_location", "typiclust", "type_coverage"],
        5,
        previous_selections=first.paths["selected"],
        representation="tfidf",
    )
    checks.check(
        "earlier rounds are never selected again", not set(first.doc_ids) & set(second.doc_ids)
    )
    checks.check(
        "earlier rounds are not candidates",
        not set(first.doc_ids) & set(second.ranking["doc_id"]),
    )
    checks.equal(
        "the ranking has every candidate",
        len(second.ranking),
        len(corpus) - len(first.doc_ids),
    )

    manifest = json.loads((root / "round2" / "selection_manifest.json").read_text())
    checks.equal(
        "the manifest counts pool, previous, candidates and selection",
        manifest["counts"],
        {"pool": 40, "previous": 5, "candidates": 35, "selected": 5, "remaining": 30},
    )
    checks.check(
        "the manifest records each previous selection's sha256",
        manifest["inputs"]["previous_selections"][0]["sha256"] is not None,
    )
    checks.equal("the manifest names the entity labels", manifest["labels"], ["DISEASE", "SYMPTOM"])
    checks.equal("the overlap table has every pair of selectors", len(second.overlap), 16)

    encoded = encode_documents(pool_path, root / "encoded", "tfidf")
    from_file = select_documents(
        pool_path, root / "from_file", ["kcenter"], 5, representations_path=encoded.path
    )
    checks.equal(
        "representations_path selects as encoding here does", from_file.doc_ids, first.doc_ids
    )
    checks.check(
        "encode_documents writes its manifest",
        (root / "encoded" / "representations_manifest.json").is_file(),
    )

    without_vectors = select_documents(corpus, root / "no_vectors", ["random", "type_coverage"], 3)
    checks.equal("random and type_coverage need no representation", len(without_vectors.doc_ids), 3)

    stranger = corpus.iloc[:2].copy()
    stranger["doc_id"] = ["elsewhere_1", "elsewhere_2"]
    stranger_path = write_corpus(stranger, root / "stranger.parquet")
    partial_path = encode_documents(corpus.iloc[:10], root / "partial", "tfidf").path
    failures = {
        "a previous doc_id outside the pool": (
            {"selectors": ["random"], "previous_selections": [stranger_path]},
            "not in corpus",
        ),
        "a selector needing vectors without a representation": (
            {"selectors": ["kcenter"]},
            "need document vectors",
        ),
        "an unknown selector": (
            {"selectors": ["patron"], "representation": "tfidf"},
            "selectors must name",
        ),
        "a selector listed twice": ({"selectors": ["random", "random"]}, "twice"),
        "selector_kwargs for a selector not in the run": (
            {"selectors": ["random"], "selector_kwargs": {"kmedoids": {}}},
            "not in selectors",
        ),
        "an unknown selector setting": (
            {
                "selectors": ["kmedoids"],
                "representation": "tfidf",
                "selector_kwargs": {"kmedoids": {"swaps": 1}},
            },
            "takes ['max_swap_passes']",
        ),
        "both representation and representations_path": (
            {
                "selectors": ["kcenter"],
                "representation": "tfidf",
                "representations_path": encoded.path,
            },
            "not both",
        ),
        "representation_kwargs with representations_path": (
            {
                "selectors": ["kcenter"],
                "representations_path": encoded.path,
                "representation_kwargs": {"min_df": 2},
            },
            "fixed by encode_documents",
        ),
        "a representations file missing pool documents": (
            {"selectors": ["kcenter"], "representations_path": partial_path},
            "no vector for 30 pool documents",
        ),
        "n_select above the candidates": (
            {"selectors": ["random"], "n_select": 41},
            "lower n_select",
        ),
    }

    for name, (arguments, match) in failures.items():
        checks.raises(
            f"{name} raises",
            ValueError,
            select_documents,
            corpus,
            root / "failed",
            **{"n_select": 3, **arguments},
            match=match,
        )

    config = root / "select.yaml"
    config.write_text(
        f"task: selection.select_documents\ncorpus: {pool_path}\noutput_dir: {root / 'cli'}\n"
        "selectors: [kcenter, type_coverage]\nn_select: 4\nrepresentation: entities\n",
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, "-m", "lab.cli", "run", str(config)], capture_output=True, text=True
    )
    checks.check(
        "lab run selection.select_documents writes the batch",
        completed.returncode == 0 and len(read_corpus(root / "cli" / "selected.parquet")) == 4,
    )


def branch_methods(root: Path):
    shown = subprocess.run(
        ["git", "-C", str(ROOT), "show", f"{BRANCH}:{BRANCH_METHODS}"],
        capture_output=True,
        text=True,
    )

    if shown.returncode != 0:
        return None

    path = root / "branch_methods.py"
    path.write_text(shown.stdout, encoding="utf-8")
    spec = importlib.util.spec_from_file_location("branch_methods", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules["branch_methods"] = module
    spec.loader.exec_module(module)

    return module


def check_branch_equivalence(checks: Checks, root: Path) -> None:
    branch = branch_methods(root)

    if branch is None:
        checks.skip(
            "equivalence with the branch's selectors", f"{BRANCH} is not in this repository"
        )
        return

    from lab.selection.selectors import SELECTORS

    pairs = {
        "random": (branch.RandomSelection, {}),
        "facility_location": (branch.FacilityLocationSelection, {}),
        "kcenter": (branch.KCenterSelection, {}),
        "typiclust": (branch.TypiClustSelection, {}),
        "kmedoids": (branch.KMedoidsSelection, {"max_swap_passes": 0}),
    }

    for name, (method, settings) in pairs.items():
        same = []

        for seed in range(10):
            candidates, previous = random_sets(seed)

            for earlier in (no_previous(candidates), previous):
                mine = SELECTORS[name](candidates, earlier, 8, random_state=seed, **settings).order
                theirs = (
                    method()
                    .select(
                        [str(index) for index in range(len(candidates))],
                        8,
                        representations=candidates.vectors,
                        selected_representations=earlier.vectors if len(earlier) else None,
                        random_state=seed,
                        **settings,
                    )
                    .selected_indices
                )
                same.append(
                    set(mine) == set(theirs) if name == "kmedoids" else list(mine) == list(theirs)
                )

        checks.check(f"{name} picks the branch's batch on 20 pools", all(same))


def main() -> int:
    checks = Checks("selection")
    corpus = multitype_corpus(40)

    with tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        check_representations(checks, corpus)
        check_language_models(checks, corpus, root)
        check_selectors(checks)
        check_consensus(checks)
        check_select_documents(checks, corpus, root)
        check_branch_equivalence(checks, root)

    return checks.report()


if __name__ == "__main__":
    run(main)
