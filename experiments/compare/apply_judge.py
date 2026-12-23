# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "torch>=2.2,<3", "transformers>=4.40,<6", "sentencepiece", "protobuf", "numpy", "pyarrow", "pyyaml",
#     "onnxruntime>=1.17", "tokenizers>=0.15",
# ]
# ///
"""Run the judge after the chain, as the agent-seatbelt hook does.

usage: uv run --script apply_judge.py SYSTEM JUDGE_FOLDER [GROUP ...]   -> runs/[GROUP/]SYSTEM_judge.jsonl

JUDGE_FOLDER holds judge.int8.onnx and tokenizer.json. The judge reads the secrets the tagger
found and drops the ones that look harmless. It never adds a finding, and it never reads one
that the rules engine also made (runs/[GROUP/]rules.jsonl). A finding it cannot read stays.
The limits below are the hook's (detectors/secret_judge.py in agent-seatbelt).
"""

import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

from compare_lib import overlaps
from predict import GROUPS, run_dir

KEEP_FROM = 0.05
BEFORE_CHARS, AFTER_CHARS, VALUE_CHARS = 300, 200, 400
MAX_TOKENS, MAX_JUDGED = 512, 32


class Judge:
    def __init__(self, folder: Path):
        self.session = onnxruntime.InferenceSession(str(folder / "judge.int8.onnx"), providers=["CPUExecutionProvider"])
        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))

    def chance(self, text: str, start: int, end: int) -> float | None:
        """P(secret), or None when the network cannot read the window."""
        offset = max(0, start - BEFORE_CHARS)
        encoding = self.tokenizer.encode(text[offset : end + AFTER_CHARS])
        first, last = start - offset, min(end, start + VALUE_CHARS) - offset
        inside = [i for i, (a, b) in enumerate(encoding.offsets) if b > a and a < last and first < b]
        if not inside or len(encoding.ids) > MAX_TOKENS:
            return None
        ids = np.array([encoding.ids], dtype=np.int64)
        feed = {"input_ids": ids, "attention_mask": np.ones_like(ids)}
        feed |= {"first": np.array([inside[0]]), "last": np.array([inside[-1]])}
        return float(self.session.run(None, feed)[0][0])

    def kept(self, text: str, spans: list[dict], rule_spans: list[dict]) -> list[dict]:
        """The spans without the secrets the judge calls harmless."""
        alone = [s for s in spans if s["label"] == "secret" and not any(overlaps(s, r) for r in rule_spans)]
        harmless = []
        for span in alone[:MAX_JUDGED]:
            chance = self.chance(text, span["start"], span["end"])
            if chance is not None and chance < KEEP_FROM:
                harmless.append(span)
        return [span for span in spans if span not in harmless]


def predictions(path: Path) -> dict[str, dict[int, list[dict]]]:
    by_set: dict[str, dict[int, list[dict]]] = defaultdict(dict)
    with open(path, encoding="utf-8") as handle:
        for record in map(json.loads, handle):
            by_set[record["set"]][record["index"]] = record["spans"]
    return by_set


def judge_group(judge: Judge, system: str, group: str) -> int:
    """Write one group's judged predictions and return how many secrets the judge dropped."""
    folder, dropped = run_dir(group), 0
    chained, rules = predictions(folder / f"{system}.jsonl"), predictions(folder / "rules.jsonl")
    with open(folder / f"{system}_judge.jsonl", "w", encoding="utf-8") as handle:
        for name, rows in GROUPS[group]().items():
            for index, row in enumerate(rows):
                spans = chained[name][index]
                kept = judge.kept(row["text"], spans, rules[name].get(index, []))
                dropped += len(spans) - len(kept)
                handle.write(json.dumps({"set": name, "index": index, "spans": kept}) + "\n")
    return dropped


def main() -> None:
    system, judge = sys.argv[1], Judge(Path(sys.argv[2]))
    for group in sys.argv[3:] or list(GROUPS):
        print(f"{group}: the judge dropped {judge_group(judge, system, group)} secrets", flush=True)


if __name__ == "__main__":
    main()
