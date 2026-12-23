# /// script
# requires-python = ">=3.12"
# dependencies = ["faker"]
# ///
"""Generate code with short passwords, look-alike code that holds none, and chat with Chinese names.

usage: uv run --script scripts/code_contrast.py [--secret N] [--harmless N] [--messages N] [--names N] [--seed S]
    -> data/synthetic/code_contrast/train.jsonl

The sentence rows hold only secrets of 16 characters or more and no Chinese name. The tagger
trained with them missed more short passwords in code and more Chinese names than the releases
before it. The frames are written by hand in synthetic/code_and_name_frames.json, never taken
from a session or a test set, and every value is generated.
"""

import argparse
import base64
import json
import random
import re
import string
from pathlib import Path

from faker import Faker

ROOT = Path(__file__).resolve().parent.parent
FRAMES = ROOT / "synthetic" / "code_and_name_frames.json"
OUT = ROOT / "data" / "synthetic" / "code_contrast"
ALPHANUMERIC = string.ascii_letters + string.digits
HEX = "0123456789abcdef"
SYMBOLS = "!#$%&*+-_=?^.~"
WALKS = ["qwerty", "asdf", "zxcvbn", "1qaz2wsx", "abc123", "qazwsx", "poiuyt"]
STEMS = ["pass", "admin", "root", "test", "welcome", "secret", "letmein", "changeme", "guest", "demo"]
PLAIN_WORD_SHARE = 0.03  # more than this, and every word beside "password" looks like one
NEIGHBOUR_SHARE = 0.5  # a real snippet seldom stands alone
SLOT = re.compile(r"\{(p|t|K|L|f|n2?|h|c8?|x|x32|d|w|i|D|A|N|o|q|V|e|E|h16|b|B)\}")
LOCALES = {"names_hant": ("zh_TW", "zh-Hant"), "names_hans": ("zh_CN", "zh-Hans")}


def random_text(picker: random.Random, length: int, chars: str) -> str:
    return "".join(picker.choice(chars) for _ in range(length))


def leet(word: str) -> str:
    return word.translate(str.maketrans("aeios", "@3105"))


def password(picker: random.Random, faker: Faker) -> str:
    """A password a person or a developer picks, 4 to 16 characters."""
    word = picker.choice([picker.choice(STEMS), faker.word(), faker.word(), faker.first_name()])
    digits, symbol = str(picker.randint(0, 2030)), picker.choice(SYMBOLS)
    if picker.random() < PLAIN_WORD_SHARE:
        return word if len(word) >= 4 else word + "1234"
    made = picker.choice(
        [
            word + digits,
            word.capitalize() + digits + symbol,
            word.capitalize() + symbol + digits,
            leet(word) + digits,
            leet(word.capitalize()) + symbol,
            symbol + word + digits,
            word + symbol + faker.word(),
            picker.choice(WALKS) + picker.choice(["", digits, symbol]),
            str(picker.randint(1000, 99999999)),
            random_text(picker, picker.randint(5, 14), ALPHANUMERIC + SYMBOLS),
            random_text(picker, picker.randint(6, 12), ALPHANUMERIC),
        ]
    )
    return made[:16] if len(made) >= 4 else made + "1234"


def token(picker: random.Random) -> str:
    return random_text(picker, picker.choice([16, 20, 24, 32, 40, 48]), picker.choice([ALPHANUMERIC, HEX]))


def fill(frame: str, values: dict[str, str], label: str, marked: set[str]) -> tuple[str, list[dict]]:
    """The frame with its slots filled, and a span over every slot in marked."""
    text, spans, at = "", [], 0
    for slot in SLOT.finditer(frame):
        text += frame[at : slot.start()]
        made = values[slot[1]]
        if slot[1] in marked:
            spans.append({"start": len(text), "end": len(text) + len(made), "label": label, "value": made})
        text, at = text + made, slot.end()
    return text + frame[at:], spans


def code_values(picker: random.Random, faker: Faker, frames: dict) -> dict[str, str]:
    return {
        "p": password(picker, faker),
        "t": token(picker),
        "K": "_".join(faker.words(2)).upper(),
        "L": picker.choice(frames["labels"]),
        "f": picker.choice(frames["fields"]),
        "n": str(picker.randint(1, 9000)),
        "h": random_text(picker, 64, HEX),
        "o": random_text(picker, picker.choice([3, 4, 4, 6, 6, 8]), string.digits),
        "c": random_text(picker, 40, HEX),
        "c8": random_text(picker, 8, HEX),
        "x": random_text(picker, picker.choice([16, 20, 32]), ALPHANUMERIC),
        "x32": random_text(picker, 32, HEX),
        "w": picker.choice(frames["words"]),
        "q": picker.choice(frames["placeholders"]),
        "V": "$" + "_".join(faker.words(picker.choice([1, 2]))).upper(),
        "e": picker.choice(frames["expressions"]),
        "E": picker.choice(frames["entities"]),
        "h16": random_text(picker, 16, HEX),
        "b": base64.b64encode(picker.randbytes(picker.choice([32, 33, 65]))).decode(),
        "B": picker.choice([string.ascii_uppercase, string.ascii_lowercase, ALPHANUMERIC, string.digits + "abcdef"]),
        "i": picker.choice(frames["identifiers"]),
        "D": picker.choice(frames["descriptions"]),
        "A": picker.choice(frames["algorithms"]),
        "N": str(picker.randint(100, 9_999_999)),
    }


def message_row(frame: str, picker: random.Random, faker: Faker, frames: dict) -> dict:
    """A chat line or a form line with a short code or a password."""
    text, spans = fill(frame, code_values(picker, faker, frames), "secret", {"p", "t", "o"})
    chinese = re.search("[\u4e00-\u9fff]", text)
    script = ("zh-Hans" if re.search("[码录请临时个这为]", text) else "zh-Hant") if chinese else "latin"
    return {"text": text, "spans": spans, "script": script}


def code_row(frame: str, picker: random.Random, faker: Faker, frames: dict) -> dict:
    """One snippet, half the time beside a harmless line, so the line itself has to decide."""
    text, spans = fill(frame, code_values(picker, faker, frames), "secret", {"p", "t"})
    if picker.random() < NEIGHBOUR_SHARE:
        other, _ = fill(picker.choice(frames["harmless"]), code_values(picker, faker, frames), "secret", set())
        if picker.random() < 0.5:
            shift = len(other) + 1
            spans = [{**span, "start": span["start"] + shift, "end": span["end"] + shift} for span in spans]
            text = f"{other}\n{text}"
        else:
            text = f"{text}\n{other}"
    script = "zh-Hant" if re.search("[\u4e00-\u9fff]", text) else "latin"
    return {"text": text, "spans": spans, "script": script}


def name_row(frame: str, picker: random.Random, faker: Faker, script: str) -> dict:
    values = {"n": faker.name(), "n2": faker.name(), "d": str(picker.randint(100, 99999))}
    text, spans = fill(frame, values, "person", {"n", "n2"})
    return {"text": text, "spans": spans, "script": script}


def seeded(locale: str, picker: random.Random) -> Faker:
    faker = Faker(locale)
    faker.seed_instance(picker.getrandbits(32))
    return faker


def generate(frames: dict, counts: dict[str, int], picker: random.Random) -> list[dict]:
    english, rows = seeded("en_US", picker), []
    harmless, messages = frames["harmless"] + frames["harmless_values"], frames["codes"] + frames["passwords_in_prose"]
    for kind, lines in (("secret", frames["secret"]), ("harmless", harmless)):
        rows += [code_row(lines[i % len(lines)], picker, english, frames) for i in range(counts[kind])]
    rows += [message_row(messages[i % len(messages)], picker, english, frames) for i in range(counts["messages"])]
    for kind, (locale, script) in LOCALES.items():
        faker = seeded(locale, picker)
        rows += [name_row(frames[kind][i % len(frames[kind])], picker, faker, script) for i in range(counts["names"] // 2)]
    picker.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--secret", type=int, default=5_000)
    parser.add_argument("--harmless", type=int, default=9_000)
    parser.add_argument("--messages", type=int, default=2_000)
    parser.add_argument("--names", type=int, default=4_000)
    parser.add_argument("--seed", type=int, default=17)
    arguments = parser.parse_args()
    frames = json.loads(FRAMES.read_text(encoding="utf-8"))
    counts = {"secret": arguments.secret, "harmless": arguments.harmless, "messages": arguments.messages}
    counts["names"] = arguments.names
    rows = generate(frames, counts, random.Random(arguments.seed))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "train.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)
    print(f"{len(rows)} rows, {sum(bool(row['spans']) for row in rows)} with a label")


if __name__ == "__main__":
    main()
