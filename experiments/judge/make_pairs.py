"""Write the judge's made-up training rows: the same value as a secret and as a harmless ID.

usage: python experiments/judge/make_pairs.py   -> data/synthetic/secret_judge/{train,pick}.jsonl

The tagger flags a value by its shape, so a request ID and an API key look the same to it.
Most rows here come in pairs that share the value and the frame, and only the name beside
the value differs. So the text around the value has to decide. Every value is random.
Each row: {"text", "candidates": [{"start", "end", "target", "weight"}]}, target 1.0 for a
secret. The output is the same on every run.
"""

import base64
import json
import random
import re
import string
from pathlib import Path

from frames import (
    CODE_FRAMES,
    FACETS,
    HARMLESS_FRAMES,
    ID_NAMES,
    OWNERS,
    PLAIN_WORD_FRAMES,
    PROSE_FRAMES,
    SECRET_FRAMES,
    SECRET_NAMES,
    SURROUNDINGS,
    URL_FRAMES,
    WEAK_PASSWORDS,
    WORDS,
)

OUT = Path(__file__).resolve().parents[2] / "data/synthetic/secret_judge"
ALPHANUMERIC = string.ascii_letters + string.digits
HEX = "0123456789abcdef"
SLOT = "\0"  # stands for the value until its place in the row is known
PASSWORD_NAMES = [name for name in SECRET_NAMES if re.search("pass|pw|secret|auth", name)]
PREFIXES = [
    "my",
    "prod",
    "test",
    "acme",
    "github",
    "stripe",
    "mail",
    "old",
    "x",
    "app",
    "billing",
    "cloud",
    "redis",
    "svc",
    "default",
]
SUFFIXES = ["a", "b", "1", "2", "value", "prod", "enc", "text"]
HARMLESS_WORD_NAMES = ["user name", "database", "role", "host", "owner", "profile"]


def random_text(picker: random.Random, length: int, chars: str = ALPHANUMERIC) -> str:
    return "".join(picker.choice(chars) for _ in range(length))


def token(picker: random.Random) -> str:
    """A value whose shape fits a key and an ID alike."""
    kind = picker.choice(["mixed", "mixed", "hex", "hex", "b64", "b64", "uuid", "sep", "slash", "prefix"])
    if kind == "hex":
        return random_text(picker, picker.choice([24, 32, 32, 40, 48, 64]), HEX)
    if kind == "b64":
        return base64.b64encode(picker.randbytes(picker.choice([18, 24, 30, 33, 45]))).decode()
    if kind == "uuid":
        return "-".join(random_text(picker, length, HEX) for length in (8, 4, 4, 4, 12))
    if kind == "sep":
        chars = ALPHANUMERIC + "-_"
        left = random_text(picker, picker.randint(6, 20), chars)
        return left + picker.choice("-_") + random_text(picker, picker.randint(8, 60), chars) + "x7"
    if kind == "slash":
        return random_text(picker, 40, ALPHANUMERIC + "/+")
    if kind == "prefix":
        head = random_text(picker, picker.randint(2, 4), string.ascii_lowercase)
        return head + "_" + random_text(picker, picker.randint(16, 40))
    return random_text(picker, picker.choice([16, 20, 24, 32, 40, 44]))


def password(picker: random.Random) -> str:
    """One of three password styles. All three are drawn, so the random stream stays fixed."""
    symbols = random_text(picker, picker.randint(10, 18), ALPHANUMERIC + "!@#%^*")
    joined = picker.choice(WORDS).title() + picker.choice(WORDS).title()
    joined += str(picker.randint(10, 9999)) + picker.choice("!#@$")
    dashed = picker.choice(WORDS) + "-" + picker.choice(WORDS) + "-" + str(picker.randint(10, 99))
    return picker.choice([symbols, joined, dashed])


def spellings(name: str) -> dict[str, str]:
    """The name as prose, snake_case, UPPER_CASE, kebab-case, PascalCase and camelCase."""
    parts = name.split()
    pascal = "".join(part.title() for part in parts)
    return {
        "w": name,
        "W": name[0].upper() + name[1:],
        "s": "_".join(parts),
        "K": "_".join(parts).upper(),
        "h": "-".join(parts),
        "P": pascal,
        "c": pascal[0].lower() + pascal[1:],
    }


def varied(picker: random.Random, name: str) -> dict[str, str]:
    if picker.random() < 0.3:
        name = picker.choice(PREFIXES) + " " + name
    if picker.random() < 0.12:
        name += " " + picker.choice(SUFFIXES)
    return spellings(name)


def surrounded(picker: random.Random, body: str, start: int) -> tuple[str, int]:
    """The body with 0 to 3 unrelated lines before it and 0 to 2 after, and the moved start."""
    before = picker.choice(["\n", "\n\n"]).join(picker.sample(SURROUNDINGS, picker.randint(0, 3)))
    after = picker.choice(["\n", "\n\n"]).join(picker.sample(SURROUNDINGS, picker.randint(0, 2)))
    head = before + "\n" if before else ""
    tail = "\n" + after if after else ""
    return head + body + tail, start + len(head)


def row(picker: random.Random, frame: str, value: str, is_secret: bool, names: dict[str, str]) -> dict:
    body = frame.format(v=SLOT, **names)
    text, start = surrounded(picker, body.replace(SLOT, value, 1), body.index(SLOT))
    candidate = {"start": start, "end": start + len(value), "target": float(is_secret), "weight": 1.0}
    return {"text": text, "candidates": [candidate]}


def unclear_name_row(picker: random.Random, value: str) -> dict:
    """A name that says nothing ("stripe salt", "river"): in doubt, the value is a secret."""
    if picker.random() < 0.7:
        words = [picker.choice(OWNERS), picker.choice(FACETS)]
    else:
        words = picker.sample(WORDS, picker.choice([1, 2]))
    frame = picker.choice(picker.choice([CODE_FRAMES, CODE_FRAMES, URL_FRAMES]))
    return row(picker, frame, value, True, spellings(" ".join(words)))


def named_pair(picker: random.Random, value: str) -> list[dict]:
    """One value in one frame, under a secret's name and under an ID's name."""
    frame = picker.choice(picker.choice([CODE_FRAMES, CODE_FRAMES, URL_FRAMES, PROSE_FRAMES]))
    secret, harmless = varied(picker, picker.choice(SECRET_NAMES)), varied(picker, picker.choice(ID_NAMES))
    return [row(picker, frame, value, True, secret), row(picker, frame, value, False, harmless)]


def framed_pair(picker: random.Random, value: str) -> list[dict]:
    """One value in a frame that says secret and in one that says ID."""
    secret = row(picker, picker.choice(SECRET_FRAMES), value, True, {})
    return [secret, row(picker, picker.choice(HARMLESS_FRAMES), value, False, {})]


def password_rows(picker: random.Random) -> list[dict]:
    frame = picker.choice(picker.choice([CODE_FRAMES, PROSE_FRAMES]))
    value = picker.choice([password(picker), picker.choice(WEAK_PASSWORDS)])
    rows = [row(picker, frame, value, True, varied(picker, picker.choice(PASSWORD_NAMES)))]
    if picker.random() < 0.4:
        word = picker.choice(WEAK_PASSWORDS)
        rows.append(row(picker, frame, word, False, varied(picker, picker.choice(HARMLESS_WORD_NAMES))))
    return rows


def draw(picker: random.Random) -> list[dict]:
    kind, value = picker.random(), token(picker)
    if picker.random() < 0.16:
        return [unclear_name_row(picker, value)]
    if kind < 0.72:
        return named_pair(picker, value)
    if kind < 0.84:
        return framed_pair(picker, value)
    if kind < 0.95:
        return password_rows(picker)
    frame, words = picker.choice(PLAIN_WORD_FRAMES)
    return [row(picker, frame, picker.choice(words), False, {})]


def build(draws: int, seed: int) -> list[dict]:
    picker = random.Random(seed)
    rows = [made for _ in range(draws) for made in draw(picker)]
    picker.shuffle(rows)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name, draws, seed in (("train", 19_500, 5), ("pick", 1_500, 6)):
        rows = build(draws, seed)
        with open(OUT / f"{name}.jsonl", "w", encoding="utf-8") as handle:
            handle.writelines(json.dumps(made, ensure_ascii=False) + "\n" for made in rows)
        print(name, len(rows), "rows,", sum(made["candidates"][0]["target"] == 1 for made in rows), "secrets")


if __name__ == "__main__":
    main()
