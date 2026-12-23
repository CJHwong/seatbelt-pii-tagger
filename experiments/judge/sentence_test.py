"""Test a release on secrets in plain sentences, through the hook's own code. Run it before every release.

usage: HOOK_PYTHON experiments/judge/sentence_test.py HOOK_SERVER_DIR MODEL_DIR

HOOK_SERVER_DIR is hooks-pii/server of an agent-seatbelt checkout, and HOOK_PYTHON the Python
of the hook's tagger venv. blind_sentences.json was written apart from the training sentences:
120 where nothing names a private value, and 120 where a word says the value is a harmless ID.
The first build of 2026.12 lost 1 secret in 8 against 2026.10 here, and no other set showed it.
"""

import json
import random
import string
import sys
from pathlib import Path

ALPHANUMERIC = string.ascii_letters + string.digits
SHAPES = {
    "40 mixed with / and +": (ALPHANUMERIC + "/+", 39, "7"),
    "32 mixed": (ALPHANUMERIC, 31, "7"),
    "32 lower": (string.ascii_lowercase + string.digits, 31, "7"),
    "32 hex": ("0123456789abcdef", 32, ""),
    "20 mixed": (ALPHANUMERIC, 19, "7"),
    "44 base64": (ALPHANUMERIC + "/+", 43, "="),
}
VALUES_PER_SHAPE = 3


def is_flagged(model, sentence: str, value: str) -> bool:
    start = sentence.index("{v}")
    spans = model.predict(sentence.replace("{v}", value))
    return any(s["label"] == "secret" and s["start"] < start + len(value) and start < s["end"] for s in spans)


def share_flagged(model, sentences: list[str], shape: tuple[str, int, str], picker: random.Random) -> float:
    chars, length, tail = shape
    results = []
    for sentence in sentences:
        for _ in range(VALUES_PER_SHAPE):
            value = "".join(picker.choice(chars) for _ in range(length)) + tail
            results.append(is_flagged(model, sentence, value))
    return sum(results) / len(results)


def main() -> None:
    sys.path.insert(0, sys.argv[1])
    from detectors.tagger import TaggerModel

    model, picker = TaggerModel(Path(sys.argv[2])), random.Random(2026)
    sentences = json.loads((Path(__file__).parent / "blind_sentences.json").read_text(encoding="utf-8"))
    for kind, wanted in (("secret", "higher is better"), ("harmless", "lower is better")):
        shares = {name: share_flagged(model, sentences[kind], shape, picker) for name, shape in SHAPES.items()}
        print(f"{kind} sentences flagged: {sum(shares.values()) / len(shares):.1%} ({wanted})")
        for name, share in shares.items():
            print(f"  {name}: {share:.1%}")


if __name__ == "__main__":
    main()
