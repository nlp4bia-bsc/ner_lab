# `lab.selection` — document selection

**Authors**: Fernando Gallego · fernando.gallego@bsc.es; Aziz Ouhida · mohamed.ouhida@bsc.es

Chooses which documents of a pool to annotate next, from their text and the entities they
already carry, before any model is trained on them (cold start). Each selector orders the
candidates; several are combined by truncated Borda count; earlier rounds condition the next.
Installed by `lab[selection]`.

| Page | Covers |
|---|---|
| [select-documents.md](select-documents.md) | `select_documents`: the selectors, earlier rounds, consensus, the outputs |
| [encode-documents.md](encode-documents.md) | `encode_documents`: the representations, encoding once for every round |

| CLI task | Function |
|---|---|
| `selection.encode_documents` | `lab.selection.encode_documents` |
| `selection.select_documents` | `lab.selection.select_documents` |

The input is a corpus as `lab.core` defines it — the whole pool, documents chosen before
included — and the batch comes out as a corpus too, so it goes to annotation, and back into
[`prepare_dataset`](../core/prepare-dataset.md), with nothing in between. Selection never runs
a model to produce entities: the entity-based representation and selector read
`entities_json` as it is.

The selection was first written by Fernando Gallego; this is its port to the library's
conventions, recorded as D163–D173 in [the decisions register](../dev/DECISIONS.md).

## Importing

```python
from lab.selection import (
    select_documents,     # the task
    encode_documents,     # vectors once, for every round
    DocumentSelection,    # what select_documents returns
)
```

The selectors live under `lab.selection.selectors`, the representations under
`lab.selection.representations` and `lab.selection.language_models`. As with `lab.ner`, names
on `lab.selection` resolve on first use.
