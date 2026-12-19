# The pieces underneath

[`train_model`](train-model.md) is an assembly of four things: an `Encoder`, a `build_model`
call, `training_arguments`, and `train`. Each is public, takes DataFrames and objects rather
than paths, and applies no policy the orchestrator adds behind your back. Use them directly
when the orchestrator's directory layout, manifests or fold handling are in the way.

They have no YAML task for exactly that reason: there is no single path a config file could
point at.

A complete pipeline built from them:

```python
from transformers import AutoTokenizer

from lab.ner import (
    Encoder, build_model, training_arguments, train, build_compute_metrics,
)
from lab.core import read_corpus
from lab.ner.training import model_encoding

corpus = read_corpus("assets/splits/disease/train_val_80_20/train.parquet")
validation = read_corpus("assets/splits/disease/train_val_80_20/validation.parquet")

base_model = "PlanTL-GOB-ES/roberta-base-biomedical-clinical-es"
tokenizer = AutoTokenizer.from_pretrained(base_model)

encoder = Encoder(tokenizer, target_label="DISEASE", language="es", max_length=256)
train_rows = encoder.encode(corpus)
validation_rows = encoder.encode(validation)

model = build_model(base_model, encoder.label2id, encoder.id2label, architecture="crf")

result = train(
    model=model,
    tokenizer=tokenizer,
    train_rows=train_rows,
    validation_rows=validation_rows,
    training_arguments=training_arguments("assets/my_run", learning_rate=2e-5),
    compute_metrics=build_compute_metrics(validation_rows, tokenizer, encoder.id2label),
    save_model=True,
    model_encoding=model_encoding(encoder, base_model, architecture="crf"),
)
```

---

## `Encoder`

Corpus in, one row per window out. Configured once and reused across a split's partitions, so
every partition shares the same `label2id` and token budget.

```python
from lab.ner import Encoder

Encoder(
    tokenizer,
    target_label,
    language,
    max_length=256,
    overlap_policy="merge_same_label_then_keep_longest",
    strategy="greedy",
    context_tokens=None,
    min_sentence_tokens=4,
    documents_per_batch=500,
    require_target_label=True,
    workers=None,
)
```

| Parameter | Default | Meaning |
|---|---|---|
| `tokenizer` | *required* | A `PreTrainedTokenizerBase`. Its special tokens are subtracted from `max_length` to get the content budget. |
| `target_label` | *required* | The entity type to tag. One label, three classes: `O`, `B-<label>`, `I-<label>`. |
| `language` | *required* | Sentence-segmentation language, an ISO 639-1 code: it picks pysbd, Punkt or ICU. Never guessed. |
| `max_length` | `256` | Token budget per window, *including* special tokens. Raises if the tokenizer's specials leave no room. |
| `overlap_policy` | `"merge_same_label_then_keep_longest"` | How overlapping gold spans are resolved. See below. |
| `strategy` | `"greedy"` | `"greedy"`, `"context"`, or a callable `(sentence_ranges, tokens, entities, text, max_content_length) -> windows`. |
| `context_tokens` | `None` | Flanking context tokens per window. Required with, and only valid with, `strategy="context"`. |
| `min_sentence_tokens` | `4` | Sentences shorter than this are merged into their neighbour. |
| `documents_per_batch` | `500` | Batch size in which `encode_parquet` reads the corpus parquet. The encoded rows are returned in one frame, so they are all held in memory either way. |
| `require_target_label` | `True` | Reject a corpus in which `target_label` never occurs — for training, a typo would otherwise produce silently all-`O` rows. Inference turns it off, since unannotated documents legitimately carry no entity. |
| `workers` | `None` | Processes that encode documents in parallel: every CPU this process may use when `None`, `1` to encode in this process. The rows are the same either way; in parallel, every document's text is queued to the workers at once, and where workers are spawned (macOS, Windows) the encoder must pickle, so a custom `strategy` cannot be a lambda. |

Methods:

| Call | Returns |
|---|---|
| `encode(corpus)` | Encode an in-memory corpus DataFrame into a row-per-window DataFrame. |
| `encode_parquet(path)` | The same, streaming a corpus parquet in `documents_per_batch` chunks. |
| `encode_document(doc_id, text, entities)` | One document's window rows, as a list of dicts. |

Attributes: `label2id`, `id2label`, `vocabulary`, `max_content_length`, plus every constructor
argument.

**Words.** Only a word's first subword carries a label; its other subwords, and any token that
is whitespace throughout (SentencePiece's bare `▁`, a byte-level token for a repeated space),
get `-100`. A word is a Unicode UAX #29 word, as ICU's word break iterator defines it, never
the tokenizer's own pre-tokenization, so every model is labelled on the same words: each
punctuation character is a word, `12.5` and `can't` are one, and so is `Ιστορικό:ΧΚΜ` — an
entity written straight after a colon cannot be labelled. `lab.core.split_into_words(text)`
returns them.

**Overlap policies.** Entities are stored in the corpus as annotated; resolving them is a
modelling choice made here, so several policies can be compared without regenerating the
corpus.

| Value | Behaviour |
|---|---|
| `"none"` | Leave overlaps alone. |
| `"error"` | Raise on any overlap. |
| `"keep_longest"` | Keep the longest span of each overlapping cluster. |
| `"keep_shortest"` | Keep the shortest. |
| `"merge_same_label_then_keep_longest"` | Merge overlapping spans that share a label into their union first, then keep the longest of what remains. The default. |

`lab.ner.encoding.describe_encoder(encoder)` returns the configuration as plain data, and
`encoder_from_description(...)` rebuilds one from it — that pair is what lets inference window
its input exactly as training did.

---

## `build_model`

```python
from lab.ner import build_model

build_model(base_model, label2id, id2label, architecture="linear", **architecture_kwargs)
```

| Parameter | Default | Meaning |
|---|---|---|
| `base_model` | *required* | Pretrained encoder, by hub name or local path. |
| `label2id` | *required* | Pass the `Encoder`'s, so the model's label ids are the ones the rows were encoded against. |
| `id2label` | *required* | The same, inverted. |
| `architecture` | `"linear"` | `"linear"`, `"crf"`, or a callable `(base_model, label2id, id2label, **kwargs) -> model`. |
| `**architecture_kwargs` | — | Forwarded to the chosen architecture, e.g. `dropout=0.2`. |

`"linear"` is the stock `AutoModelForTokenClassification` head. `"crf"` is
`lab.ner.models.lab_ner.LabNerCRFForTokenClassification`, a transformers model of its own
(D175): a linear-chain CRF over the window's labelled
words — each word's first subword, the positions whose label is not `-100` — rather than over
its tokens, so transitions link one word to the next (D154, D156). It takes `dropout` (`0.1`)
and `constrain_transitions` (`True`, which excludes the transitions no well-formed BIO sequence
takes: starting on `I-`, and `O → I-`). Its loss is the chain's negative log-likelihood per
labelled word, on the scale of a linear model's cross-entropy (D158). It decodes by Viterbi,
and decoding reads the rows' `labels` for where the chain runs, which prediction rows carry too,
or a plain `word_mask` (D182). It is built from its configuration, and the pretrained encoder
at `base_model` is put in place of the randomly initialised one (D177).
A callable must return a model whose `forward` accepts `input_ids`/`attention_mask`/`labels`
and returns an object with `loss` and `logits`. A callable that returns a `PreTrainedModel`
saves as a folder you can publish, like the builtins; a plain `nn.Module` saves bare weights,
which only `load_model(architecture=...)` reloads (D184).

---

## `training_arguments`

```python
from lab.ner import training_arguments

training_arguments(output_dir, **overrides) -> TrainingArguments
```

Builds `transformers.TrainingArguments` from `lab.ner.training.DEFAULTS`, overridden by
whatever you pass. Every keyword `TrainingArguments` accepts is accepted here, so this is a
starting point rather than a wrapper — build your own and hand it to `train` if the defaults
are in the way.

The defaults:

| Key | Value | | Key | Value |
|---|---|---|---|---|
| `learning_rate` | `3e-5` | | `save_total_limit` | `1` |
| `num_train_epochs` | `10` | | `load_best_model_at_end` | `True` |
| `per_device_train_batch_size` | `16` | | `metric_for_best_model` | `span_strict_f1` |
| `per_device_eval_batch_size` | `16` | | `greater_is_better` | `True` |
| `gradient_accumulation_steps` | `1` | | `seed` | `42` |
| `weight_decay` | `0.01` | | `optim` | `adamw_torch_fused` |
| `max_grad_norm` | `1.0` | | `report_to` | `none` |
| `lr_scheduler_type` | `linear` | | `dataloader_num_workers` | `2` |
| `logging_strategy` / `eval_strategy` / `save_strategy` | `epoch` | | `ddp_find_unused_parameters` | `False` |

`metric_for_best_model` defaults to `span_strict_f1`, which requires the `compute_metrics`
built by `build_compute_metrics`. Pass `metric_for_best_model="eval_loss"` with
`greater_is_better=False` to train without any span scoring.

**Mixed precision is not in the defaults.** It is resolved per device: bf16 wherever it
exists, fp16 on pre-Ampere cards that lack it, neither without CUDA. bf16 carries fp32's
exponent range, so a gradient never underflows and no loss scaling is needed, and tensor-core
throughput is identical on every device that has both — so there is nothing to trade against.
Naming either `fp16` or `bf16` in the overrides turns the resolution off and takes exactly
what you passed. Whichever way it lands is recorded in the run manifest beside the GPU that
ran it.

---

## `train`

One training run. Everything that decides *what* is trained is already in the objects you
pass; these parameters decide how the run itself behaves.

```python
from lab.ner import train

train(
    model,
    tokenizer,
    train_rows,
    validation_rows,
    training_arguments,
    compute_metrics=None,
    train_compute_metrics=None,
    trainer_class=None,
    early_stopping_patience=5,
    pad_to_multiple_of=8,
    ignore_index=-100,
    metrics_scope="eval",
    save_model=False,
    track_resources=False,
    run_metadata=None,
    model_encoding=None,
) -> TrainingResult
```

| Parameter | Default | Meaning |
|---|---|---|
| `model` | *required* | Anything `build_model` returns, or your own. |
| `tokenizer` | *required* | The tokenizer the rows were encoded with. |
| `train_rows` | *required* | `Encoder` output for the training partition. |
| `validation_rows` | *required* | `Encoder` output for the validation partition. |
| `training_arguments` | *required* | A `TrainingArguments`. Its `output_dir` is where this run writes. |
| `compute_metrics` | `None` | Handed straight to the Trainer. Build one with `build_compute_metrics`. |
| `train_compute_metrics` | `None` | Used for the extra training-set pass under `metrics_scope="both"`. |
| `trainer_class` | `None` | Defaults to `CRFTrainer` for a CRF model, `Trainer` otherwise. |
| `early_stopping_patience` | `5` | Epochs without improvement before stopping. `None` disables it. |
| `pad_to_multiple_of` | `8` | Pad batches to a multiple of this. Batches always pad on the right, whatever the tokenizer's `padding_side`, so predictions line up with the rows they are decoded against. |
| `ignore_index` | `-100` | Label id excluded from the loss and from scoring. |
| `metrics_scope` | `"eval"` | `"both"` also scores the training set each epoch, at the cost of a second pass. |
| `save_model` | `False` | Keep the weights. Otherwise the selection checkpoints are removed afterwards, including when training raises. |
| `track_resources` | `False` | Wall clock, energy, emissions and peak VRAM, via codecarbon. |
| `run_metadata` | `None` | Extra keys recorded in `training_summary.json`. |
| `model_encoding` | `None` | Written beside saved weights as `encoding.json`. Build it with `lab.ner.training.model_encoding`. |

**Returns** a `TrainingResult` with `trainer`, `model`, `metrics`, `epoch_metrics`, `summary`,
`output_dir`, `resources` and `paths`.

`epoch_metrics.parquet` and `training_summary.json` are always written to
`training_arguments.output_dir`. Without `model_encoding`, a saved directory cannot be loaded
by `lab.ner.inference`. A builtin model is saved with `save_pretrained`, its network code
included, so `best_model/` can be published as it is, but for a README (D179; see
[publishing.md](publishing.md)). `save_model=True` with early stopping requires
`load_best_model_at_end=True`, or the saved weights would be the last epoch's rather than the
best epoch's; `train` raises rather than letting that through.

---

## `build_compute_metrics` and `evaluate_predictions`

Span metrics, SemEval 2013 Task 9.1 style via `nervaluate`, plus token diagnostics. The two
take the same arguments; `build_compute_metrics` returns a callable for
`train(compute_metrics=...)`, `evaluate_predictions` scores an array you already have.

```python
from lab.ner import build_compute_metrics, evaluate_predictions

build_compute_metrics(
    rows, tokenizer, id2label,
    ignore_index=-100, min_overlap_percentage=40.0,
    include_tokens=True, include_by_entity=True, include_confusion=False,
) -> Callable

evaluate_predictions(rows, predictions, tokenizer, id2label, ...) -> dict
```

| Parameter | Default | Meaning |
|---|---|---|
| `rows` | *required* | The same frame, in the same order, that produced the dataset being scored. |
| `predictions` | *required* (`evaluate_predictions` only) | Logits or predicted label ids. |
| `tokenizer` | *required* | Used to map tokens back to character offsets. |
| `id2label` | *required* | The `Encoder`'s, so ids mean what they meant at encoding time. |
| `ignore_index` | `-100` | Label id excluded from scoring. |
| `min_overlap_percentage` | `40.0` | Character overlap a predicted span needs against a gold one to count in the partial scenario. Strict and exact ignore it. |
| `include_tokens` | `True` | Add token-level precision/recall/F1. |
| `include_by_entity` | `True` | Add per-entity-type token metrics. |
| `include_confusion` | `False` | Add the token confusion matrix. |

Span metrics are the canonical result and are always computed, in four scenarios — `strict`,
`exact`, `partial`, `ent_type` — flattened to keys like `span_strict_f1`, which is what
`metric_for_best_model` defaults to. Character metrics come with them: `char_precision`,
`char_recall`, `char_f1` and the counts `char_correct` / `char_missed` / `char_spurious`,
the character being the unit, so a boundary that is nearly right scores nearly full marks
instead of zero. So do entity-weighted character metrics, `entity_char_precision`, `entity_char_recall`,
`entity_char_f1`, where each entity weighs the same whatever its length. The three families are `lab.core.score_spans`, `score_characters` and `score_entity_characters`
applied to the spans reconstructed from the rows; `lab.ner.evaluation.span_metrics` is the
call that joins them, and `token_diagnostics` the call that adds the token half.
