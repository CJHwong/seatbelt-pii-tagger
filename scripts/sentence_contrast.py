"""Generate sentences that hold a random value: a secret when nothing names it, harmless when an ID word does.

usage: python3 scripts/sentence_contrast.py [--rows N] [--seed S]
    -> data/synthetic/sentence_contrast/train.jsonl

The tagger learned secrets beside a name ("api_key = ...") and random values in tool output
that are no secret. A secret in a plain sentence ("I pasted X into the chat") got lost
between them. Each pair in synthetic/sentence_pairs.json is one sentence in two forms, and
both forms here hold the same value, so the words around the value decide. Every value is
random, and the sentences were written for training, never taken from a session or a test.

A third kind of row is terminal output with commits, digests and UUIDs that no word names
(synthetic/bare_id_frames.json). Without it the tagger learned "no name means a secret" for
every listing of git. A secret in a sentence never gets a commit's shape, 40 hex characters.
"""

import argparse
import base64
import json
import random
import re
import string
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAIRS = ROOT / "synthetic" / "sentence_pairs.json"
BARE_IDS = ROOT / "synthetic" / "bare_id_frames.json"
OUT = ROOT / "data" / "synthetic" / "sentence_contrast"
ALPHANUMERIC = string.ascii_letters + string.digits
LOWER = string.ascii_lowercase + string.digits
HEX = "0123456789abcdef"


def load_pairs() -> list[dict]:
    return json.loads(PAIRS.read_text(encoding="utf-8"))


def random_text(picker: random.Random, length: int, chars: str) -> str:
    return "".join(picker.choice(chars) for _ in range(length))


def value(picker: random.Random) -> str:
    """A random value with at least one digit, in a shape that fits a key and an ID alike."""
    kind = picker.choice(["mixed", "mixed", "slash", "lower", "hex", "b64"])
    if kind == "b64":
        return base64.b64encode(picker.randbytes(picker.choice([18, 24, 30, 32, 33]))).decode()
    chars, lengths = {
        "mixed": (ALPHANUMERIC, [16, 20, 24, 32, 40, 48]),
        "slash": (ALPHANUMERIC + "/+", [40]),
        "lower": (LOWER, [20, 24, 32, 40]),
        "hex": (HEX, [32, 32, 48, 64]),
    }[kind]
    return random_text(picker, picker.choice(lengths) - 1, chars) + picker.choice(string.digits)


def filled(template: str, made: str, script: str, is_secret: bool) -> dict:
    start = template.index("{v}")
    span = {"start": start, "end": start + len(made), "label": "secret", "value": made}
    return {"text": template.replace("{v}", made), "spans": [span] if is_secret else [], "script": script}


def bare_id(picker: random.Random, kind: str) -> str:
    """A git commit, whole or short, a SHA-256 digest or a UUID."""
    if kind == "uuid":
        return "-".join(random_text(picker, length, HEX) for length in (8, 4, 4, 4, 12))
    length = {"commit": 40, "digest": 64}.get(kind) or picker.randint(7, 12)
    return random_text(picker, length, HEX)


def load_bare_id_frames() -> list[str]:
    return json.loads(BARE_IDS.read_text(encoding="utf-8"))


def bare_id_row(frame: str, picker: random.Random) -> dict:
    text = re.sub(r"\{(commit|short|digest|uuid)\}", lambda slot: bare_id(picker, slot[1]), frame)
    return {"text": text, "spans": [], "script": "zh-Hant" if re.search("[\u4e00-\u9fff]", text) else "latin"}


def generate(pairs: list[dict], count: int, picker: random.Random) -> list[dict]:
    """count rows. Each pair gets the same share, and both of its forms hold the same value."""
    rows = []
    for index in range(count // 2):
        pair, made = pairs[index % len(pairs)], value(picker)
        rows.append(filled(pair["bare"], made, pair["script"], True))
        rows.append(filled(pair["named"], made, pair["script"], False))
    picker.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--rows", type=int, default=8_000)
    parser.add_argument("--bare-ids", type=int, default=6_000)
    parser.add_argument("--seed", type=int, default=13)
    arguments = parser.parse_args()
    picker, frames = random.Random(arguments.seed), load_bare_id_frames()
    rows = generate(load_pairs(), arguments.rows, picker)
    rows += [bare_id_row(frames[index % len(frames)], picker) for index in range(arguments.bare_ids)]
    picker.shuffle(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "train.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"{len(rows)} rows, {sum(bool(row['spans']) for row in rows)} with a secret")


if __name__ == "__main__":
    main()
