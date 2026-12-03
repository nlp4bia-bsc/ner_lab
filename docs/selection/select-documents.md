# Select documents to annotate

```python
from lab.selection import select_documents

result = select_documents(
    corpus="assets/pool.parquet",
    output_dir="assets/selection/round_02",
    selectors=["kcenter", "facility_location", "type_coverage"],
    n_select=50,
    previous_selections=["assets/selection/round_01/selected.parquet"],
    representations_path="assets/representations/representations.parquet",
)

result.doc_ids       # the 50 documents, best first
result.ranking       # every candidate: rank, points, votes, each selector's rank and columns
result.overlap       # how much each pair of selectors' batches agree
result.summary()     # "50 of 950 candidates selected by kcenter, facility_location, type_coverage (50 selected before)"
```

```yaml
task: selection.select_documents
corpus: assets/pool.parquet
output_dir: assets/selection/round_02
selectors: [kcenter, facility_location, type_coverage]
n_select: 50
previous_selections: [assets/selection/round_01/selected.parquet]
representations_path: assets/representations/representations.parquet
```

| Parameter | Default | Meaning |
|---|---|---|
| `corpus` | *required* | The whole pool, as a corpus frame or parquet, documents chosen in earlier rounds included. |
| `output_dir` | *required* | Where the outputs are written. Created if missing; a rerun overwrites it. |
| `selectors` | *required* | One selector or several, from the table below. Several are combined by truncated Borda count. |
| `n_select` | *required* | How many documents to choose. Must not exceed the candidates left. |
| `previous_selections` | `()` | Corpus parquets of documents chosen before — earlier runs' `selected.parquet`, or the annotated documents back from annotators. A single path is accepted. Every `doc_id` must be in `corpus`. |
| `representation` | `None` | Encode the pool in this run: `tfidf`, `transformer`, `alps` or `entities` (see [encode-documents.md](encode-documents.md)). |
| `representation_kwargs` | `None` | That representation's own settings, e.g. `{model: FremyCompany/BioLORD-2023-M}`. |
| `representations_path` | `None` | Instead, the `representations.parquet` that `encode_documents` wrote. Every pool document must have a vector. |
| `selector_kwargs` | `None` | Each selector's own settings, keyed by selector: `{kmedoids: {max_swap_passes: 3}}`. An unknown key raises with the ones it takes. |
| `random_state` | `20260701` | Seeds every selector and ALPS. `--random-state` sets it from the command line. |

Exactly one of `representation` and `representations_path` is needed when a selector reads
vectors — every selector but `random` and `type_coverage`. A run has one representation:
every selector in it reads the same vectors.

**Returns** a `DocumentSelection` with `doc_ids`, `ranking`, `overlap`, `manifest` and `paths`.

## Outputs

| File | Holds |
|---|---|
| `selected.parquet` | The batch as corpus rows, in rank order, with their `entities_json` as they were in the pool. It is a valid corpus. |
| `ranking.parquet` | One row per candidate, in aggregate order: `doc_id`, `selected`, `rank` (1 to `n_select` for the batch), `points`, `votes`, `best_rank`, then per selector `<selector>_rank` and its own columns as `<selector>_<column>`. |
| `overlap.parquet` | Every ordered pair of selectors: `shared` documents, `union` and `jaccard`. |
| `selection_manifest.json` | The pool's and each previous selection's path, sha256 and size, the representations file's, every parameter, the counts (pool, previous, candidates, selected, remaining), the entity labels and each selector's diagnostics. |

## Rounds

Each round's input is the same pool, with every earlier batch in `previous_selections`. Those
documents leave the candidates, and they condition the selectors: diversity is measured from
them, clusters already holding one are visited later, and `type_coverage` counts their entities
from the start. When annotated documents come back, passing them — rather than the
`selected.parquet` that sent them out — gives `type_coverage` their gold entities.

The chain of rounds is in the manifests: each records the files it read and their sha256. An
output folder per round (`round_01/`, `round_02/`) is the round number.

## The selectors

| Selector | Reads | Picks | Its order |
|---|---|---|---|
| `random` | nothing | Seeded random sampling — the baseline. | Its random priority. |
| `facility_location` | vectors | Greedy facility location (Wei, Iyer & Bilmes, ICML 2015): the batch that best covers the candidates in cosine similarity. | Greedy: largest coverage gain first. |
| `kmedoids` | vectors | PAM k-medoids (Kaufman & Rousseeuw 1990) over cosine distance. | Each medoid's leave-one-out contribution to the objective, largest first. |
| `kcenter` | vectors | Greedy farthest-first k-center, the core-set of Sener & Savarese (ICLR 2018). | The pick order: farthest first. |
| `typiclust` | vectors | TypiClust (Hacohen, Dekel & Weinshall, ICML 2022): the most typical document of each under-covered k-means cluster. | The clusters' visiting order. |
| `kmeans` | vectors | The document nearest each centroid of an under-covered k-means cluster. With `representation: alps`, this is ALPS (Yuan, Lin & Boyd-Graber, EMNLP 2020). | The clusters' visiting order. |
| `type_coverage` | entities | Greedy coverage of entity labels with diminishing returns. | Greedy: largest gain first. |

Earlier rounds count as already chosen in every selector but `random`.

### `facility_location`

Maximises Σᵢ maxⱼ s(i, j) over the candidates i, with s = (cos + 1) / 2 and j running over
the batch and the previous selections. Lazy greedy (Minoux 1978) computes the same batch as
plain greedy without an n × n matrix: memory stays linear in the pool. No settings.

### `kmedoids`

Minimises Σᵢ minⱼ d(i, j), d = 1 − cos, with the previous selections as medoids that never
move. Its build step is facility location's greedy — the same objective — so **without swaps
it picks exactly `facility_location`'s batch**, and in a consensus the two vote much alike.
Up to `max_swap_passes` passes (default `10`) then make the single best swap of a medoid for a
non-medoid, stopping at the first pass that finds none that lowers the cost.

**The swaps are expensive.** They hold the full n × n distance matrix — n² × 4 bytes, 1.6 GB
for 20,000 candidates — and a pass costs O(k·n²) for a batch of k. On a large pool, lower
`max_swap_passes`, or use `facility_location`, which costs neither.

### `kcenter`

Each pick is the candidate farthest from everything chosen, the previous selections included.
Without earlier rounds the first pick is the medoid, the candidate closest to all others. No
settings.

### `typiclust` and `kmeans`

Both run k-means (20 initialisations, seeded) over the previous selections and the candidates
together, with `n_clusters` defaulting to their count plus `n_select`. Clusters are visited in
turn: fewest documents taken so far first, earlier rounds included, then most candidates left.
`typiclust` takes each cluster's most typical candidate — typicality being 1 / the mean cosine
distance to its `typicality_knn` (default `20`) nearest neighbours in the cluster — and breaks
ties between clusters by that typicality; `kmeans` takes the candidate nearest the centroid and
breaks ties by cluster label.

ALPS is `kmeans` over ALPS's surprisal vectors: `selectors: [kmeans]` with `representation:
alps`. Over other vectors `kmeans` is plain k-means sampling, and the name says so.

### `type_coverage`

Maximises Σ over labels of log(1 + entities of that label in the selection), the previous
selections counted from the start: each further entity of a label is worth less, so labels
the selection lacks are drawn in. Every label weighs the same.

It reads `entities_json` as it is — gold, a dictionary's matches, or predictions you made
with [`predict_entities`](../ner/predict-entities.md) and wrote into the pool. **Predicted
entities cover only the labels the model predicts**: a label it misses gains nothing. A
candidate without entities gains nothing either; when `n_select` exceeds the candidates that
have entities, the rest of the batch follows corpus order, with a warning, and when none has
entities it raises.

## Several selectors

Each selector orders the same candidates; in its batch of `n_select`, rank r earns
`n_select` − r + 1 points and every other candidate 0 (truncated Borda count; de Borda 1781,
and Dwork et al., *Rank aggregation methods for the Web*, WWW 2001). The batch is the
`n_select` candidates with most points, ties going to more selectors (`votes`), then the better
best rank, then corpus order. Every selector counts the same. One selector is its own order.

**A consensus keeps no selector's set property.** Diversity selectors choose a batch as a set
— kcenter's picks are far from each other — and summing points keeps that for none of them:
kcenter may pick a document and k-medoids a near-duplicate, and the consensus may keep both.
A consensus says where the criteria agree, not which batch is most diverse. `overlap.parquet`
shows how much they agreed.
