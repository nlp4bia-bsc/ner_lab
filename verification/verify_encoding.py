"""Verify the encoding leaf modules: overlaps, segmentation, windowing, tagging, rows."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _harness import Checks, run

from lab.core import (
    describe_sentence_segmenter,
    merge_ranges,
    merge_sentences_crossing_entities,
    merge_short_sentences,
    sentence_segmenter,
    sentence_token_ranges,
    split_into_sentences,
    split_into_words,
    tokenize_document,
)
from lab.core.stats import words_of
from lab.ner.encoding import (
    IGNORE_INDEX,
    build_iob2_labels,
    build_label_vocabulary,
    build_row,
    build_window,
    compute_max_content_length,
    resolve_entities,
    select_context_windows,
    select_greedy_windows,
    special_token_template,
    split_oversized_sentence,
)

TEXT = (
    "El paciente refiere fiebre alta desde el lunes. "
    "Se observa neumonia bilateral en la radiografia. "
    "No refiere dolor toracico ni disnea de reposo. "
    "Se pauta tratamiento antibiotico durante diez dias."
)


def entity(start: int, end: int, label: str = "DISEASE", text: str | None = None) -> dict:
    return {"start": start, "end": end, "label": label, "text": text or TEXT[start:end]}


def verify_overlaps(checks: Checks) -> None:
    text = "neumonia bilateral grave"
    outer = {"start": 0, "end": 24, "label": "DISEASE", "text": text}
    inner = {"start": 0, "end": 8, "label": "DISEASE", "text": "neumonia"}
    other = {"start": 9, "end": 18, "label": "SYMPTOM", "text": "bilateral"}

    checks.equal(
        "none keeps every overlap",
        len(resolve_entities("d", [outer, inner], text, "none")),
        2,
    )
    checks.equal(
        "keep_longest collapses to the longest",
        resolve_entities("d", [outer, inner], text, "keep_longest")[0]["end"],
        24,
    )
    checks.equal(
        "keep_shortest collapses to the shortest",
        resolve_entities("d", [outer, inner], text, "keep_shortest")[0]["end"],
        8,
    )
    checks.raises(
        "error policy raises on overlap",
        ValueError,
        resolve_entities,
        "d",
        [outer, inner],
        text,
        "error",
    )
    checks.equal(
        "error policy accepts disjoint spans",
        len(resolve_entities("d", [inner, {**other, "start": 9}], text, "error")),
        2,
    )

    merged = resolve_entities(
        "d",
        [inner, {"start": 9, "end": 24, "label": "DISEASE", "text": "bilateral grave"}],
        text,
        "merge_same_label_then_keep_longest",
    )
    checks.equal("adjacent same-label spans are not merged", len(merged), 2)

    overlapping_same_label = [
        {"start": 0, "end": 18, "label": "DISEASE", "text": "neumonia bilateral"},
        {"start": 9, "end": 24, "label": "DISEASE", "text": "bilateral grave"},
    ]
    fused = resolve_entities("d", overlapping_same_label, text, "merge_same_label_then_keep_longest")

    checks.equal("overlapping same-label spans fuse", len(fused), 1)
    checks.equal("fused span covers both", (fused[0]["start"], fused[0]["end"]), (0, 24))
    checks.equal("fused text is re-read from the document", fused[0]["text"], text)

    extra = {**inner, "id": "T1", "note": "kept"}
    preserved = resolve_entities("d", [extra], text, "none")[0]

    checks.equal("extra entity keys survive", preserved["id"], "T1")
    checks.equal("unrelated keys survive too", preserved["note"], "kept")

    checks.raises(
        "span past the end of the text raises",
        ValueError,
        resolve_entities,
        "d",
        [{"start": 0, "end": 99, "label": "DISEASE", "text": text}],
        text,
        "none",
    )
    checks.raises(
        "mismatched entity text raises",
        ValueError,
        resolve_entities,
        "d",
        [{"start": 0, "end": 8, "label": "DISEASE", "text": "wrong"}],
        text,
        "none",
    )
    checks.raises(
        "inverted span raises",
        ValueError,
        resolve_entities,
        "d",
        [{"start": 8, "end": 2, "label": "DISEASE", "text": ""}],
        text,
        "none",
    )
    checks.raises(
        "unknown policy raises",
        ValueError,
        resolve_entities,
        "d",
        [inner],
        text,
        "keep_middle",
    )


def verify_segmentation(checks: Checks, tokenizer) -> None:
    sentences = split_into_sentences(TEXT, "es")

    checks.equal("four sentences", len(sentences), 4)
    checks.check(
        "sentence spans round-trip",
        all(TEXT[s["start"]:s["end"]] == s["text"] for s in sentences),
    )
    checks.equal("sentences start at zero", sentences[0]["start"], 0)
    checks.equal("sentences reach the end", sentences[-1]["end"], len(TEXT))

    tokens = tokenize_document(TEXT, tokenizer)

    checks.check("document tokenizes", len(tokens) > 0)
    checks.check(
        "token offsets round-trip",
        all(TEXT[t["start"]:t["end"]] for t in tokens),
    )
    checks.check("tokens carry word ids", all("word_id" in t for t in tokens))
    checks.check(
        "token offsets are non-decreasing",
        all(a["start"] <= b["start"] for a, b in zip(tokens, tokens[1:])),
    )

    ranges = sentence_token_ranges(sentences, tokens)

    checks.equal("one range per sentence", len(ranges), len(sentences))
    checks.equal("ranges tile the token stream", ranges[0]["token_start"], 0)
    checks.equal("last range ends at the last token", ranges[-1]["token_end"], len(tokens))
    checks.check(
        "ranges are contiguous",
        all(a["token_end"] == b["token_start"] for a, b in zip(ranges, ranges[1:])),
    )

    crossing = [entity(40, 60)]
    merged = merge_sentences_crossing_entities(sentences, crossing, TEXT)

    checks.check("an entity spanning a boundary merges its sentences", len(merged) < len(sentences))
    checks.equal("merging preserves coverage", merged[-1]["end"], len(TEXT))
    checks.equal(
        "no entity leaves the sentences alone",
        len(merge_sentences_crossing_entities(sentences, [], TEXT)),
        len(sentences),
    )

    short = merge_short_sentences(ranges, 1000, TEXT)
    checks.equal("a huge minimum merges everything", len(short), 1)
    checks.equal(
        "a zero minimum merges nothing", len(merge_short_sentences(ranges, 0, TEXT)), len(ranges)
    )

    fused = merge_ranges(ranges[0], ranges[1], TEXT)

    checks.equal("merge_ranges takes the left start", fused["token_start"], ranges[0]["token_start"])
    checks.equal("merge_ranges takes the right end", fused["token_end"], ranges[1]["token_end"])
    checks.equal("merge_ranges rebuilds the text", fused["text"], TEXT[fused["start"]:fused["end"]])


SEGMENTER_TEXTS = {
    "es": "  El Dr. García 𝐀 llegó ayer. Está bien.\n\n\nOtra frase 😀 más.  ",
    "pt": "  O Dr. Silva 𝐀 chegou ontem. Ele está bem.\n\n\nOutra frase 😀 mais.  ",
    "ca": "  El metge 𝐀 va arribar ahir. Està bé!\n\n\n  Una altra frase 😀 més.  ",
}


def verify_sentence_segmenters(checks: Checks) -> None:
    checks.equal("es goes to pysbd", sentence_segmenter("es"), "pysbd")
    checks.equal("pt goes to Punkt", sentence_segmenter("pt"), "punkt")
    checks.equal("ca goes to ICU", sentence_segmenter("ca"), "icu")

    for code in ("sp", "xx", "ES", "spa"):
        checks.raises(
            f"{code!r} is not an ISO 639-1 code",
            ValueError,
            sentence_segmenter,
            code,
            match="ISO 639-1",
        )

    checks.raises(
        "splitting with an unknown code raises", ValueError, split_into_sentences, TEXT, "sp"
    )
    checks.equal(
        "the description names the segmenter and its version",
        sorted(describe_sentence_segmenter("pt")),
        ["segmenter", "version"],
    )

    for language, text in SEGMENTER_TEXTS.items():
        backend = sentence_segmenter(language)
        sentences = split_into_sentences(text, language)
        first = sentences[0]["start"]

        checks.equal(f"{backend}: three sentences", len(sentences), 3)
        checks.check(
            f"{backend}: spans round-trip",
            all(text[s["start"]:s["end"]] == s["text"] for s in sentences),
        )
        checks.check(
            f"{backend}: spans are contiguous",
            all(a["end"] == b["start"] for a, b in zip(sentences, sentences[1:])),
        )
        checks.check(
            f"{backend}: spans start at the first non-whitespace character",
            text[:first].isspace() and not text[first].isspace(),
        )
        checks.equal(f"{backend}: spans reach the end", sentences[-1]["end"], len(text))
        checks.check(
            f"{backend}: no sentence opens on whitespace",
            not any(s["text"][0].isspace() for s in sentences),
        )
        checks.equal(
            f"{backend}: offsets survive characters outside the BMP",
            sentences[-1]["text"].split()[0],
            {"es": "Otra", "pt": "Outra", "ca": "Una"}[language],
        )

        for blank in ("", "   ", "\n\n"):
            checks.equal(
                f"{backend}: {blank!r} has no sentences", split_into_sentences(blank, language), []
            )

    for code in ("cs", "et", "fi", "ml", "no", "pt", "sl", "sv", "tr"):
        checks.check(
            f"the vendored Punkt model for {code!r} loads",
            split_into_sentences("Uno dos. Tres cuatro.", code),
        )


def verify_offset_trimming(checks: Checks, tokenizers: dict) -> None:
    text = "El paciente\n\n  consume alcohol y tabaco.\n"

    for name, tokenizer in tokenizers.items():
        raw = tokenizer(
            text,
            add_special_tokens=False,
            return_offsets_mapping=True,
            truncation=False,
        )
        tokens = tokenize_document(text, tokenizer)

        checks.equal(
            f"{name}: trimming drops no token",
            len(tokens),
            sum(1 for start, end in raw["offset_mapping"] if end > start),
        )
        checks.equal(
            f"{name}: trimming leaves the token ids alone",
            [token["token_id"] for token in tokens],
            [
                token_id
                for token_id, (start, end) in zip(raw["input_ids"], raw["offset_mapping"])
                if end > start
            ],
        )
        checks.check(
            f"{name}: no offset begins on whitespace unless the token is all whitespace",
            all(
                not text[token["start"]].isspace()
                or text[token["start"]:token["end"]].isspace()
                for token in tokens
            ),
        )
        checks.check(
            f"{name}: whitespace-only tokens keep their offsets",
            all(
                (token["start"], token["end"]) == (int(start), int(end))
                for token, (start, end) in zip(
                    tokens,
                    [pair for pair in raw["offset_mapping"] if pair[1] > pair[0]],
                )
                if text[int(start):int(end)].isspace()
            ),
        )
        checks.equal(
            f"{name}: ends are untouched",
            [token["end"] for token in tokens],
            [int(end) for start, end in raw["offset_mapping"] if end > start],
        )

    byte_level = tokenizers["gpt2"]
    untrimmed = byte_level(
        text, add_special_tokens=False, return_offsets_mapping=True, truncation=False
    )["offset_mapping"]

    checks.check(
        "the byte-level tokenizer reports untrimmed offsets to begin with",
        any(end > start and text[start].isspace() for start, end in untrimmed),
    )

    start = text.index("alcohol")
    entity = {"start": start, "end": start + len("alcohol"), "label": "DISEASE"}
    labelled = build_iob2_labels(
        tokenize_document(text, byte_level), [entity | {"text": "alcohol"}], "DISEASE"
    )
    opening = [token for token in labelled if token["label"] == "B-DISEASE"]

    checks.equal("the entity opens exactly one span", len(opening), 1)
    checks.equal(
        "the opening token starts where the entity starts", opening[0]["start"], entity["start"]
    )


def sentencepiece_like_tokenizer():
    """A Unigram + Metaspace tokenizer that, like mdeberta's, emits a bare `▁` before `ΑΥ`."""
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    vocab = [
        ("<unk>", 0.0), ("▁", -2.0), ("ΑΥ", -3.0), ("▁και", -1.0),
        ("(", -3.0), (")", -3.0), ("▁π", -2.0), ("νευμονία", -3.0),
    ]
    backend = Tokenizer(models.Unigram(vocab, unk_id=0))
    backend.pre_tokenizer = pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always")
    backend.decoder = decoders.Metaspace()

    return PreTrainedTokenizerFast(tokenizer_object=backend, unk_token="<unk>")


def verify_words(checks: Checks, tokenizers: dict) -> None:
    text = "δυσπνοια-ορθοπνοια, (ΑΥ) 12.5 mg can't Ιστορικό:ΧΚΜ\n\nΣΝ: 3:4"
    words = split_into_words(text)

    checks.equal(
        "words follow UAX #29, untailored",
        [word["text"] for word in words],
        [
            "δυσπνοια", "-", "ορθοπνοια", ",", "(", "ΑΥ", ")", "12.5", "mg", "can't",
            "Ιστορικό:ΧΚΜ", "ΣΝ", ":", "3", ":", "4",
        ],
    )
    checks.check(
        "word offsets round-trip",
        all(text[word["start"]:word["end"]] == word["text"] for word in words),
    )
    checks.equal(
        "words and whitespace tile the text",
        "".join(word["text"] for word in words),
        "".join(text.split()),
    )
    checks.equal("an empty text has no words", split_into_words(""), [])
    checks.equal(
        "statistics count the words that hold a letter or digit",
        words_of("Can't stop: 12.5 mg, ΑΥ!"),
        ["can't", "stop", "12.5", "mg", "αυ"],
    )

    bert_tokens = tokenize_document("12.5 mg", tokenizers["bert"])
    checks.equal(
        "subwords of one UAX #29 word share its id, whatever the tokenizer splits",
        [token["word_id"] for token in bert_tokens],
        [0, 0, 0, 1],
    )

    gpt2_tokens = tokenize_document("dolor  agudo", tokenizers["gpt2"])
    checks.equal(
        "a token that is whitespace throughout belongs to no word",
        [(token["token"], token["word_id"]) for token in gpt2_tokens],
        [("d", 0), ("olor", 0), ("Ġ", None), ("Ġag", 1), ("udo", 1)],
    )

    tokenizer = sentencepiece_like_tokenizer()
    piece_text = "και ΑΥ (ΑΥ) πνευμονία"
    entities = [
        {"start": 4, "end": 6, "label": "DISEASE", "text": "ΑΥ"},
        {"start": 8, "end": 10, "label": "DISEASE", "text": "ΑΥ"},
        {"start": 12, "end": 21, "label": "DISEASE", "text": "πνευμονία"},
    ]
    tokens = tokenize_document(piece_text, tokenizer)
    labelled = build_iob2_labels(tokens, entities, "DISEASE")
    vocabulary = build_label_vocabulary("DISEASE")
    row = build_row(labelled, vocabulary["label2id"], [], [])
    id2label = vocabulary["id2label"]

    checks.equal(
        "a bare ▁ is no word, so the entity after it keeps its label",
        [
            (token["token"], "IGNORED" if label == IGNORE_INDEX else id2label[label])
            for token, label in zip(tokens, row["labels"])
        ],
        [
            ("▁και", "O"), ("▁", "IGNORED"), ("ΑΥ", "B-DISEASE"), ("▁", "IGNORED"),
            ("(", "O"), ("ΑΥ", "B-DISEASE"), (")", "O"), ("▁π", "B-DISEASE"),
            ("νευμονία", "IGNORED"),
        ],
    )

    def piece_word_labels(entities: list[dict]) -> list[tuple[str, str]]:
        labelled = build_iob2_labels(tokens, entities, "DISEASE")
        labels = build_row(labelled, vocabulary["label2id"], [], [])["labels"]

        return [
            (token["token"], "IGNORED" if label == IGNORE_INDEX else id2label[label])
            for token, label in zip(tokens[:3], labels)
        ]

    checks.equal(
        "an entity starting on a bare ▁ opens on the word after it, not as an orphan I",
        piece_word_labels([{"start": 3, "end": 6, "label": "DISEASE", "text": " ΑΥ"}]),
        [("▁και", "O"), ("▁", "IGNORED"), ("ΑΥ", "B-DISEASE")],
    )
    checks.equal(
        "an entity starting on a bare ▁ stays apart from one of its type just before it",
        piece_word_labels(
            [
                {"start": 0, "end": 3, "label": "DISEASE", "text": "και"},
                {"start": 3, "end": 6, "label": "DISEASE", "text": " ΑΥ"},
            ]
        ),
        [("▁και", "B-DISEASE"), ("▁", "IGNORED"), ("ΑΥ", "B-DISEASE")],
    )

    def word_labels(text: str, entities: list[dict]) -> list[tuple[str, str]]:
        tokens = tokenize_document(text, tokenizers["bert"])
        labelled = build_iob2_labels(tokens, entities, "DISEASE")
        labels = build_row(labelled, vocabulary["label2id"], [], [])["labels"]

        return [
            (token["token"], "IGNORED" if label == IGNORE_INDEX else id2label[label])
            for token, label in zip(tokens, labels)
        ]

    checks.equal(
        "an entity starting inside a word labels that word B, so the next is no orphan I",
        word_labels(
            "l'hipertensio arterial",
            [{"start": 2, "end": 22, "label": "DISEASE", "text": "hipertensio arterial"}],
        ),
        [
            ("l", "B-DISEASE"), ("'", "IGNORED"), ("hip", "IGNORED"), ("##ert", "IGNORED"),
            ("##ens", "IGNORED"), ("##io", "IGNORED"), ("arterial", "I-DISEASE"),
        ],
    )
    checks.equal(
        "an entity inside one word labels that word instead of vanishing",
        word_labels("3mg diario", [{"start": 1, "end": 3, "label": "DISEASE", "text": "mg"}]),
        [("3", "B-DISEASE"), ("##mg", "IGNORED"), ("dia", "O"), ("##rio", "IGNORED")],
    )
    checks.equal(
        "an entity ending inside a word still labels only the words it overlaps",
        word_labels(
            "fiebre alta3 hoy",
            [{"start": 0, "end": 11, "label": "DISEASE", "text": "fiebre alta"}],
        ),
        [
            ("fi", "B-DISEASE"), ("##eb", "IGNORED"), ("##re", "IGNORED"),
            ("alta", "I-DISEASE"), ("##3", "IGNORED"), ("ho", "O"), ("##y", "IGNORED"),
        ],
    )


def verify_windowing(checks: Checks, tokenizer) -> None:
    sentences = split_into_sentences(TEXT, "es")
    tokens = tokenize_document(TEXT, tokenizer)
    ranges = sentence_token_ranges(sentences, tokens)
    entities = [entity(20, 31)]

    windows = select_greedy_windows(ranges, tokens, entities, TEXT, 1000)

    checks.equal("a generous budget gives one window", len(windows), 1)
    checks.equal("that window covers the document", windows[0]["token_end"], len(tokens))

    tight = select_greedy_windows(ranges, tokens, entities, TEXT, 12)

    checks.check("a tight budget gives several windows", len(tight) > 1)
    checks.check(
        "no window exceeds the budget",
        all(w["token_end"] - w["token_start"] <= 12 for w in tight),
    )
    checks.check(
        "greedy windows do not overlap",
        all(a["token_end"] <= b["token_start"] for a, b in zip(tight, tight[1:])),
    )
    checks.equal(
        "greedy windows cover every token",
        sum(w["token_end"] - w["token_start"] for w in tight),
        len(tokens),
    )
    checks.check("greedy windows carry no core", all("core_token_start" not in w for w in tight))

    contexts = select_context_windows(ranges, tokens, entities, TEXT, 64, context_tokens=8)

    checks.check("context windows carry a core", all("core_token_start" in w for w in contexts))
    checks.check(
        "cores tile the document",
        [w["core_token_start"] for w in contexts][0] == 0,
    )
    checks.check(
        "cores are contiguous",
        all(
            a["core_token_end"] == b["core_token_start"] for a, b in zip(contexts, contexts[1:])
        ),
    )
    checks.check(
        "context extends beyond the core",
        any(w["token_start"] < w["core_token_start"] for w in contexts),
    )
    checks.check(
        "no context window exceeds the budget",
        all(w["token_end"] - w["token_start"] <= 64 for w in contexts),
    )

    no_context = select_context_windows(ranges, tokens, entities, TEXT, 64, context_tokens=0)
    checks.check(
        "zero context makes the window its core",
        all(
            w["token_start"] == w["core_token_start"] and w["token_end"] == w["core_token_end"]
            for w in no_context
        ),
    )

    oversized = split_oversized_sentence(ranges[0], tokens, entities, TEXT, 4)

    checks.check("an oversized sentence splits", len(oversized) > 1)
    checks.check(
        "each piece fits the budget",
        all(p["token_end"] - p["token_start"] <= 4 for p in oversized),
    )
    checks.equal(
        "pieces cover the whole sentence",
        (oversized[0]["token_start"], oversized[-1]["token_end"]),
        (ranges[0]["token_start"], ranges[0]["token_end"]),
    )

    window = build_window(0, 5, tokens, TEXT)
    checks.equal("build_window spans the token range", window["start"], tokens[0]["start"])
    checks.equal("build_window ends on the last token", window["end"], tokens[4]["end"])
    checks.equal("build_window text matches", window["text"], TEXT[window["start"]:window["end"]])


def verify_tagging(checks: Checks, tokenizer) -> None:
    tokens = tokenize_document(TEXT, tokenizer)
    entities = [entity(20, 31)]

    labelled = build_iob2_labels(tokens, entities, "DISEASE")
    tags = [token.get("label") for token in labelled]

    checks.equal("every token is labelled", len(labelled), len(tokens))
    checks.equal("B- appears exactly once", tags.count("B-DISEASE"), 1)
    checks.check("I- follows B-", tags.index("B-DISEASE") < len(tags))
    checks.check("tokens outside the entity are O", tags[0] == "O")
    checks.check(
        "the entity's characters are covered",
        all(
            token.get("label", "O") != "O"
            for token in labelled
            if 20 <= token["start"] < 31
        ),
    )

    checks.equal(
        "a non-target label is ignored",
        set(token.get("label") for token in build_iob2_labels(tokens, entities, "SYMPTOM")),
        {"O"},
    )
    checks.equal(
        "no entities gives all O",
        set(token.get("label") for token in build_iob2_labels(tokens, [], "DISEASE")),
        {"O"},
    )

    two = build_iob2_labels(tokens, [entity(20, 31), entity(58, 76)], "DISEASE")
    checks.equal(
        "two entities give two B- tags",
        [token.get("label") for token in two].count("B-DISEASE"),
        2,
    )

    vocabulary = build_label_vocabulary("DISEASE")

    checks.equal(
        "vocabulary is O/B/I",
        sorted(vocabulary["label2id"]),
        ["B-DISEASE", "I-DISEASE", "O"],
    )
    checks.equal("O is id zero", vocabulary["label2id"]["O"], 0)
    checks.equal(
        "id2label inverts label2id",
        {v: k for k, v in vocabulary["label2id"].items()},
        vocabulary["id2label"],
    )
    checks.equal(
        "an arbitrary label builds a vocabulary",
        sorted(build_label_vocabulary("GENE")["label2id"]),
        ["B-GENE", "I-GENE", "O"],
    )
    checks.raises("an empty label raises", ValueError, build_label_vocabulary, "  ")


def verify_rows(checks: Checks, tokenizers: dict) -> None:
    for name, tokenizer in tokenizers.items():
        prefix, suffix = special_token_template(tokenizer)
        round_trip = tokenizer.encode("a", add_special_tokens=True)
        probe = tokenizer.encode("a", add_special_tokens=False)

        checks.equal(f"{name}: template reassembles the encoding", [*prefix, *probe, *suffix], round_trip)
        checks.equal(
            f"{name}: budget accounts for the template",
            compute_max_content_length(prefix, suffix, 256),
            256 - len(prefix) - len(suffix),
        )

    tokenizer = tokenizers["bert"]
    prefix, suffix = special_token_template(tokenizer)
    tokens = tokenize_document(TEXT, tokenizer)
    vocabulary = build_label_vocabulary("DISEASE")
    labelled = build_iob2_labels(tokens[:20], [entity(20, 31)], "DISEASE")

    row = build_row(labelled, vocabulary["label2id"], prefix, suffix)

    checks.equal(
        "input_ids length includes the template",
        len(row["input_ids"]),
        len(labelled) + len(prefix) + len(suffix),
    )
    checks.equal("labels align with input_ids", len(row["labels"]), len(row["input_ids"]))
    checks.equal("attention mask is all ones", set(row["attention_mask"]), {1})
    checks.equal(
        "special tokens are masked out",
        row["labels"][:len(prefix)] + row["labels"][len(row["labels"]) - len(suffix):],
        [IGNORE_INDEX] * (len(prefix) + len(suffix)),
    )
    checks.equal("token_offsets exclude the template", len(row["token_offsets"]), len(labelled))
    checks.equal("word_ids exclude the template", len(row["word_ids"]), len(labelled))

    unlabelled = [{k: v for k, v in token.items() if k != "label"} for token in labelled]
    context_row = build_row(unlabelled, vocabulary["label2id"], prefix, suffix)

    checks.equal(
        "tokens with no label are masked",
        set(context_row["labels"]),
        {IGNORE_INDEX},
    )

    word_ids = [token["word_id"] for token in labelled]
    content_labels = row["labels"][len(prefix):len(row["labels"]) - len(suffix)]
    continuations = [
        index
        for index in range(1, len(word_ids))
        if word_ids[index] is not None and word_ids[index] == word_ids[index - 1]
    ]

    checks.check(
        "continuation subwords are masked",
        all(content_labels[index] == IGNORE_INDEX for index in continuations),
    )


def main() -> int:
    from transformers import AutoTokenizer

    checks = Checks("encoding leaves")

    tokenizers = {
        "bert": AutoTokenizer.from_pretrained("bert-base-uncased"),
        "gpt2": AutoTokenizer.from_pretrained("gpt2"),
    }

    verify_overlaps(checks)
    verify_segmentation(checks, tokenizers["bert"])
    verify_sentence_segmenters(checks)
    verify_offset_trimming(checks, tokenizers)
    verify_words(checks, tokenizers)
    verify_windowing(checks, tokenizers["bert"])
    verify_tagging(checks, tokenizers["bert"])
    verify_rows(checks, tokenizers)

    return checks.report()


if __name__ == "__main__":
    run(main)
