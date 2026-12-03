# Verification

Behavioural checks for `lab`, kept outside `src/` so they are never packaged or installed.
They are plain scripts, not a test suite — run them directly, read the output.

```bash
uv venv .venv-verify --python 3.12
uv pip install --python .venv-verify pandas pyarrow pyyaml pysbd nltk icu4py transformers datasets accelerate nervaluate "ray[tune]" optuna
uv pip install --python .venv-verify scikit-learn networkx faiss-cpu sentence-transformers rapidfuzz scipy matplotlib
uv pip install --python .venv-verify torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
uv pip install --python .venv-verify --no-deps -e .

.venv-verify/bin/python verification/run_all.py
```

`torch` is the CPU build, and `faiss-cpu` stands in for the `faiss-gpu` the `nel` extra
prefers on Linux. `lab.core` never imports torch — `verify_layering.py` checks that — but
`lab.ner.models`, `lab.ner.training`, `lab.ner.hpo` and `lab.nel`'s encoder retrievers do,
and a CPU wheel is enough:
the end-to-end training checks run against a randomly initialized miniature BERT written to
a temporary directory, so nothing is downloaded. Everything but `verify_hpo.py` runs in
seconds; that one starts a local Ray instance for its mini-sweep and adds a minute or two.

| Script | Covers |
|---|---|
| `verify_layering.py` | the one-way import rule: `core` imports no task subpackage, task subpackages never import each other, `core` and the CLI import no torch |
| `verify_data.py` | labels, BRAT reading, the canonical schema, stratification, splitting, `prepare_dataset` |
| `verify_encoding.py` | overlap policies, segmentation, sentence segmenter routing (pysbd, Punkt, ICU), UAX #29 words, a word labelled by its first token inside an entity (mid-word starts), windowing, IOB2 tagging, row assembly |
| `verify_encoder.py` | `Encoder` construction and encoding, custom strategies, NER-API equivalence |
| `verify_models.py` | BIO constraint masks, the architecture registry, custom factories, the `max_length` forward-pass check |
| `verify_chain.py` | the CRF chain against brute-force enumeration of every tag path (log-partition, path score, Viterbi, marginals; 1 and 3 heads, padded and empty chains, constraints on and off, float16), the per-word loss and its gradients, gold-path checks, packing and unpacking |
| `verify_training.py` | row conversion, right-padding collation, `training_arguments`, the word-level CRF chain (no `O → I` penalty on a split word), and linear + CRF training end to end |
| `verify_evaluation.py` | span reconstruction, nervaluate scoring, character metrics, entity-weighted character metrics, token metrics |
| `verify_assessment.py` | `train_model`: fold rotation, both split modes, manifests, aggregation |
| `verify_hpo.py` | search-space forms, variants, trial scoring, OOM handling, a real two-trial Ray sweep, the winner block re-run through `train_model` |
| `verify_inference.py` | span decoding, `predict_entities` end to end, scoring against gold and against a reference |
| `verify_ensemble.py` | voting and two-stage decoding, one-member equivalence with `predict_entities`, CRF marginals and Viterbi tags on the labelled words only, `ensemble.json` and weight digests, `fit_ensemble` and `predict_ensemble` end to end |
| `verify_multihead.py` | multihead encoding against the single-label encoder head by head, per-head micro and macro scoring, collation, the head-balanced loss, `train_multihead` k-fold, saving and loading under the head catalogue, `predict_multihead`, the multihead CRF (per-head chains, loss, `multihead_crf` saved and loaded, marginal span scores, `constrain_transitions`), a two-trial `search_multihead` sweep and its winner re-run |
| `verify_analysis.py` | strict events against `span_metrics`, pairing (uncredited exact, fragmentation, merging, Dice assignment), `target_label`, exposure and UAX #29 word counts, subgroups and the document bootstrap, the oracle budget, `read_predictions`, `analyze_predictions` end to end with its figures and through `lab run` |
| `verify_selection.py` | TF-IDF and entity representations, the transformer and ALPS encoders on a randomly initialized miniature BERT (batching, pooling, truncation, seeded sampling), lazy-greedy facility location against plain greedy, k-medoids' build against facility location and its swaps against brute-force single swaps, k-center against farthest-first, the clustering and type-coverage selectors, truncated Borda and its tie-breaks, the overlap table, `encode_documents` and `select_documents` end to end and through `lab run`, every selector against the `feat/selection-&-analysis` branch's code (skipped without that branch) |
| `verify_nel.py` | nlp4bia-linking's own tests, side-by-side equivalence with it, `link_entities` end to end on every method, with a hierarchy, with the reranker |

Everything runs on synthetic fixtures built by `fixtures.py`, so the scripts pass on a
machine with no corpora at all. Two groups of checks additionally use real data and skip
cleanly when it is missing:

- **Real corpora** — `NER_LAB_SAMPLES`, defaulting to `~/bsc/NER-API/data_samples`.
- **NER-API equivalence** — `NER_API_ROOT`, defaulting to `~/bsc/NER-API`. Runs the old
  `DataLoader` and the new `Encoder` over the same 60 documents for both window strategies,
  and asserts the resulting frames are identical. Byte-level tokenizers are skipped by
  design: `tokenize_document` trims the leading space out of each token's offset and NER-API
  does not, so sentence assignment and windowing legitimately differ.
- **nlp4bia-linking equivalence** — `NLP4BIA_LINKING_ROOT`, defaulting to
  `~/bsc/nlp4bia-linking`. Runs every matcher, the sparse retrievers, RRF, the metrics, the
  graph distances and the readers from both packages over the same synthetic gazetteer and
  mentions, and asserts the candidates are identical.

A skip is printed, never silently passed. Check the summary line for a skip count before
trusting a green run.
