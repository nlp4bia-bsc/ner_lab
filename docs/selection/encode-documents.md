# Encode documents for selection

```python
from lab.selection import encode_documents

encoded = encode_documents(
    corpus="assets/pool.parquet",
    output_dir="assets/representations/biolord",
    representation="transformer",
    representation_kwargs={"model": "FremyCompany/BioLORD-2023-M"},
)

encoded.path       # assets/representations/biolord/representations.parquet
encoded.matrix     # one row per document, in corpus order
```

```yaml
task: selection.encode_documents
corpus: assets/pool.parquet
output_dir: assets/representations/biolord
representation: transformer
representation_kwargs:
  model: FremyCompany/BioLORD-2023-M
```

Encoding with a language model is the expensive step of a selection. Run it once, where the
model fits — typically a GPU node — and pass the file to every round's
[`select_documents`](select-documents.md) as `representations_path`. Encode the whole pool,
documents chosen before included: selectors place candidates relative to them.
`select_documents` can also encode in the run itself, with the same `representation` and
`representation_kwargs`.

| Parameter | Default | Meaning |
|---|---|---|
| `corpus` | *required* | The pool, as a corpus frame or parquet. |
| `output_dir` | *required* | Receives `representations.parquet` (`doc_id \| embedding`) and `representations_manifest.json`. |
| `representation` | *required* | `tfidf`, `transformer`, `alps` or `entities`. |
| `representation_kwargs` | `None` | Its own settings, below. An unknown key raises with the ones it takes. |
| `random_state` | `20260701` | Seeds ALPS's token sampling. |

**Returns** a `DocumentRepresentations` with `doc_ids`, `matrix`, `path` and `manifest`.

## The representations

### `tfidf`

Word n-gram TF-IDF over each whole document, sublinear term frequency, L2-normalised. No stop
words and no language setting: inverse document frequency already weighs down what every
document has, in any language.

| Setting | Default | Meaning |
|---|---|---|
| `ngram_range` | `[1, 2]` | Word n-gram lengths. |
| `min_df` | `1` | Drop terms in fewer documents (a count) or a smaller share (a fraction). |
| `max_df` | `1.0` | Drop terms in more documents, as a count or a share. |
| `max_features` | `10000` | Keep the most frequent terms. The matrix is dense — documents × `max_features` × 4 bytes — so `null`, the whole vocabulary, can run to millions of columns with bigrams. |

### `transformer`

Any Hugging Face encoder with a fast tokenizer: BioLORD-2023 (`FremyCompany/BioLORD-2023`, or
`-M` for other languages than English), MedCPT's article encoder
(`ncbi/MedCPT-Article-Encoder`, English) or any other. Each document is cut into windows of
`max_length` tokens overlapping by `stride`, by the tokenizer's own overflow; each window is
pooled and L2-normalised, and a document is the mean of its windows weighted by their tokens,
L2-normalised. Windows of all documents are batched together, shortest first.

| Setting | Default | Meaning |
|---|---|---|
| `model` | *required* | Hub name or local path. Never chosen for you from a language. |
| `pooling` | `"mean"` | `"mean"` over the window's tokens, as sentence-transformers models such as BioLORD are trained, or `"cls"`, the first token, which **MedCPT expects**. |
| `max_length` | `512` | Window length in tokens, special tokens included. Above the model's limit it raises. |
| `stride` | `64` | Tokens shared by consecutive windows. |
| `batch_size` | `16` | Windows per forward pass. |
| `device` | CUDA if available | Any torch device. |

### `alps`

ALPS's surprisal vectors (Yuan, Lin & Boyd-Graber, EMNLP 2020), for the `kmeans` selector.
`sample_fraction` of a document's content tokens, drawn with `random_state`, are scored by a
masked language model without masking; each one's cross-entropy goes in the vector at its
token position, the rest stay 0, and the vector is L2-normalised.

**Only the first `max_length` tokens of a document are scored**, as in the paper: the vector
is indexed by token position, so a second window would add unrelated tokens' surprisal to the
same slots. Longer documents are truncated, with a warning that counts them.

| Setting | Default | Meaning |
|---|---|---|
| `model` | *required* | A masked language model with a fast tokenizer, e.g. a PubMedBERT, RoBERTa-es-biomedical or XLM-R checkpoint. |
| `max_length` | `256` | Tokens scored per document, and the vector's width. |
| `sample_fraction` | `0.15` | Share of content tokens scored, at least one. |
| `batch_size` | `8` | Documents per forward pass. |
| `device` | CUDA if available | Any torch device. |

### `entities`

Each document's entities per 100 words, one column per label of `entities_json`, plus a
`no_entities` column: a document without entities is 1 there and 0 elsewhere, so all such
documents share one profile instead of a zero vector, which would sit farther from every
document than any other could. Words are UAX #29 words, as everywhere in the library. With
diversity selectors this chooses varied entity profiles rather than varied text. No settings.

The entities are read as they are; no model is run to produce them.
