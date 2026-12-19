"""Verify that saved models are standard transformers folders, loadable without lab."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _harness import Checks, run
from fixtures import tiny_base_model

LABEL2ID = {"O": 0, "B-D": 1, "I-D": 2}
ID2LABEL = {0: "O", 1: "B-D", 2: "I-D"}
CRF_FILES = {
    "config.json",
    "model.safetensors",
    "configuration_lab_ner.py",
    "modeling_lab_ner.py",
    "modeling_crf.py",
    "chain.py",
    "packing.py",
    "bio.py",
}

OUTSIDE_LAB = """
import json, sys

class NoLab:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name == "lab" or name.startswith("lab."):
            raise ModuleNotFoundError(f"lab is blocked here, but {name} was imported")

sys.meta_path.insert(0, NoLab)

import torch
from transformers import AutoModelForTokenClassification

model = AutoModelForTokenClassification.from_pretrained(sys.argv[1], trust_remote_code=True)
model.eval()
input_ids = torch.tensor(json.loads(sys.argv[2]))
word_mask = torch.tensor(json.loads(sys.argv[3]))

with torch.no_grad():
    tags = model.decode(input_ids=input_ids, attention_mask=torch.ones_like(input_ids), word_mask=word_mask)

print(json.dumps({"class": type(model).__name__, "tags": tags.tolist()}))
"""


def verify_crf(checks: Checks) -> None:
    import torch
    from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

    from lab.ner.inference.loading import load_pretrained_model
    from lab.ner.models import build_model
    from lab.ner.models.lab_ner import LabNerCRFConfig, LabNerCRFForTokenClassification

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base_model = tiny_base_model(root, tokenizer)

        torch.manual_seed(0)
        model = build_model(
            str(base_model), LABEL2ID, ID2LABEL, architecture="crf", dropout=0.2,
            constrain_transitions=True,
        )

        checks.check("a CRF builds as a transformers model", isinstance(model, LabNerCRFForTokenClassification))
        checks.equal("its config is the CRF's own", type(model.config), LabNerCRFConfig)
        checks.equal("labels sit in the standard id2label", model.config.id2label, ID2LABEL)
        checks.equal("dropout is classifier_dropout", model.config.classifier_dropout, 0.2)

        pretrained = AutoModel.from_pretrained(str(base_model), add_pooling_layer=False).state_dict()
        checks.check(
            "the encoder carries the base model's pretrained weights",
            model.backbone.state_dict().keys() == pretrained.keys()
            and all(torch.equal(value, pretrained[key]) for key, value in model.backbone.state_dict().items()),
        )

        bound = 1 / model.config.backbone_config.hidden_size**0.5
        weight = model.classifier.weight.detach()
        checks.check(
            "the emission layer starts as PyTorch's default linear layer, uniform within 1/sqrt(fan_in)",
            float(weight.abs().max()) <= bound
            and float(model.classifier.bias.detach().abs().max()) <= bound
            and float(weight.std()) > bound / 4,
        )
        checks.check(
            "the CRF scores start uniform in ±0.1",
            all(
                0.0 < float(scores.detach().abs().max()) <= 0.1
                for scores in (model.chain.start_transitions, model.chain.transitions, model.chain.end_transitions)
            ),
        )

        model_dir = root / "saved"
        model.save_pretrained(model_dir)
        tokenizer.save_pretrained(model_dir)

        tokenizer_files = {path.name for path in model_dir.iterdir() if "token" in path.name or path.name == "vocab.txt"}

        checks.equal(
            "save_pretrained writes the config, weights and network code, and nothing else",
            {path.name for path in model_dir.iterdir()} - tokenizer_files,
            CRF_FILES,
        )

        config = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        checks.equal("config.json names its model_type", config["model_type"], "lab_ner_crf")
        checks.equal(
            "and maps the Auto classes to the saved code",
            config["auto_map"],
            {
                "AutoConfig": "configuration_lab_ner.LabNerCRFConfig",
                "AutoModelForTokenClassification": "modeling_crf.LabNerCRFForTokenClassification",
            },
        )
        checks.equal("it nests the encoder's configuration", config["backbone_config"]["model_type"], "bert")

        model.eval()
        input_ids = torch.tensor([tokenizer.encode("fiebre alta y dolor de cabeza")])
        attention_mask = torch.ones_like(input_ids)
        labels = torch.full_like(input_ids, -100)
        labels[0, 1:-1:2] = 0
        word_mask = labels != -100

        with torch.no_grad():
            emissions = model(input_ids=input_ids, attention_mask=attention_mask).logits
            tags = model.decode_from_emissions(emissions, labels=labels)
            marginals = model.marginals_from_emissions(emissions, labels=labels)

        loaded = AutoModelForTokenClassification.from_pretrained(model_dir)
        loaded.eval()

        with torch.no_grad():
            loaded_emissions = loaded(input_ids=input_ids, attention_mask=attention_mask).logits

        checks.check("it loads back through AutoModelForTokenClassification", isinstance(loaded, LabNerCRFForTokenClassification))
        checks.check("with the same emissions", torch.allclose(emissions, loaded_emissions))
        checks.check("the same Viterbi tags", torch.equal(tags, loaded.decode_from_emissions(loaded_emissions, labels=labels)))
        checks.check(
            "and the same marginals",
            torch.allclose(marginals, loaded.marginals_from_emissions(loaded_emissions, labels=labels)),
        )
        checks.check(
            "its constraint masks are rebuilt, not left uninitialised",
            torch.equal(loaded.chain.invalid_start, model.chain.invalid_start)
            and torch.equal(loaded.chain.invalid_transitions, model.chain.invalid_transitions),
        )
        checks.check(
            "a word_mask decodes as the labels do",
            torch.equal(tags, model.decode_from_emissions(emissions, word_mask=word_mask)),
        )
        checks.raises(
            "labels and word_mask together raise",
            ValueError,
            model.decode_from_emissions,
            emissions,
            labels,
            word_mask,
            match="either labels or word_mask",
        )

        remote = load_pretrained_model(model_dir, use_remote_code=True)
        remote.eval()

        checks.check(
            "use_remote_code runs the copy saved with the model",
            type(remote).__module__.startswith("transformers_modules"),
        )

        with torch.no_grad():
            remote_emissions = remote(input_ids=input_ids, attention_mask=attention_mask).logits

        checks.check("and decodes alike", torch.equal(tags, remote.decode_from_emissions(remote_emissions, labels=labels)))

        environment = {**os.environ, "PYTHONPATH": "", "HF_MODULES_CACHE": str(root / "modules")}
        outside = subprocess.run(
            [
                sys.executable,
                "-c",
                OUTSIDE_LAB,
                str(model_dir),
                json.dumps(input_ids.tolist()),
                json.dumps(word_mask.tolist()),
            ],
            capture_output=True,
            text=True,
            env=environment,
        )

        if not checks.equal("a process where lab cannot be imported loads it", outside.returncode, 0):
            print(outside.stderr[-2000:])
            return

        result = json.loads(outside.stdout.strip().splitlines()[-1])

        checks.equal("as the CRF class", result["class"], "LabNerCRFForTokenClassification")
        checks.equal("and decodes as lab does", result["tags"], tags.tolist())


MULTIHEAD_FILES = {
    "config.json",
    "model.safetensors",
    "configuration_lab_ner.py",
    "modeling_lab_ner.py",
    "modeling_multihead.py",
    "chain.py",
    "packing.py",
    "bio.py",
}


def verify_multihead(checks: Checks) -> None:
    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    from lab.ner.encoding.tagging import build_label_vocabulary
    from lab.ner.models.lab_ner import LabNerMultiHeadCRFForTokenClassification
    from lab.ner.models.lab_ner.modeling_multihead_crf import HEAD_TAGS
    from lab.ner.multihead import build_multihead_crf_model, build_multihead_model

    checks.equal(
        "a multihead chain's tags are in the encoder's order, O, B, I",
        [label.split("-")[0] for label in HEAD_TAGS.values()],
        [label.split("-")[0] for label in build_label_vocabulary("X")["id2label"].values()],
    )

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    entity_labels = ["DISEASE", "SYMPTOM"]

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        base_model = tiny_base_model(root, tokenizer)

        linear = build_multihead_model(str(base_model), entity_labels)
        linear.save_pretrained(root / "multihead")

        checks.equal(
            "a multihead model saves its config, weights and network code, and nothing else",
            {path.name for path in (root / "multihead").iterdir()},
            MULTIHEAD_FILES,
        )

        torch.manual_seed(0)
        model = build_multihead_crf_model(str(base_model), entity_labels, constrain_transitions=False)
        model.save_pretrained(root / "multihead_crf")
        model.eval()

        checks.equal(
            "a multihead CRF saves the multihead's files and its own",
            {path.name for path in (root / "multihead_crf").iterdir()},
            MULTIHEAD_FILES | {"modeling_multihead_crf.py"},
        )

        loaded = AutoModelForTokenClassification.from_pretrained(root / "multihead_crf")
        loaded.eval()

        input_ids = torch.tensor([tokenizer.encode("fiebre alta y dolor de cabeza")])
        attention_mask = torch.ones_like(input_ids)
        word_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        word_mask[0, 1:-1:2] = True
        labels = torch.where(word_mask, 0, -100).unsqueeze(-1).expand(-1, -1, len(entity_labels))

        with torch.no_grad():
            emissions = model(input_ids=input_ids, attention_mask=attention_mask).logits
            tags = model.decode_from_emissions(emissions, labels=labels)
            loaded_tags = loaded.decode(input_ids=input_ids, attention_mask=attention_mask, word_mask=word_mask)

        checks.check("it loads back as the multihead CRF", isinstance(loaded, LabNerMultiHeadCRFForTokenClassification))
        checks.equal("with its catalogue", loaded.entity_labels, entity_labels)
        checks.check("and its unconstrained chains", not loaded.chain.invalid_transitions.any())
        checks.check("a word_mask decodes every head as the labels do", torch.equal(tags, loaded_tags))


def verify_linear(checks: Checks) -> None:
    from transformers import AutoTokenizer

    from lab.ner.inference.loading import load_pretrained_model
    from lab.ner.models import build_model

    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        model = build_model(str(tiny_base_model(root, tokenizer)), LABEL2ID, ID2LABEL)
        model.save_pretrained(root / "linear")

        checks.equal(
            "a linear model ships no code of its own",
            sorted(path.name for path in (root / "linear").glob("*.py")),
            [],
        )
        checks.equal(
            "so use_remote_code loads it on the installed transformers",
            type(load_pretrained_model(root / "linear", use_remote_code=True)).__module__.split(".")[0],
            "transformers",
        )


def verify_old_folder(checks: Checks) -> None:
    from lab.ner.inference.loading import load_model

    with tempfile.TemporaryDirectory() as tmp:
        old = Path(tmp)
        (old / "model.safetensors").write_bytes(b"")
        (old / "encoding.json").write_text(
            json.dumps({"model": {"architecture": "crf", "base_model": "x"}, "encoding": {}}),
            encoding="utf-8",
        )

        checks.raises(
            "a CRF folder an older lab saved raises saying so",
            FileNotFoundError,
            load_model,
            old,
            match="saved by a lab older than D175",
        )


def main() -> int:
    checks = Checks("saving")

    verify_crf(checks)
    verify_multihead(checks)
    verify_linear(checks)
    verify_old_folder(checks)

    return checks.report()


if __name__ == "__main__":
    run(main)
