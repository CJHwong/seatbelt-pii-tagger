# /// script
# requires-python = ">=3.12"
# dependencies = ["faker"]
# ///
"""Write the judge's made-up training rows: the same value as a secret and as a harmless ID.

usage: uv run --script experiments/judge/make_pairs.py   -> data/synthetic/secret_judge/{train,pick}.jsonl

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
import sys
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
from sentences import (
    CHINESE_ACTS,
    CHINESE_IDS,
    CHINESE_WHEN,
    CHINESE_WHO,
    CHINESE_WHOLE,
    CLAUSES_AFTER,
    CLAUSES_BEFORE,
    ENGLISH_ACTS,
    ENGLISH_WHEN,
    ENGLISH_WHERE,
    ENGLISH_WHO,
    ENGLISH_WHOLE,
    OTHER_IDS,
    OTHER_WHOLE,
    WRAPS,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/synthetic/secret_judge"
sys.path.insert(0, str(ROOT / "scripts"))
from code_contrast import FRAMES as CODE_CONTRAST_FRAMES
from code_contrast import SLOT as CODE_SLOT
from code_contrast import code_values, seeded
from sentence_contrast import bare_id, load_bare_id_frames, load_pairs

CODE_CONTRAST = json.loads(CODE_CONTRAST_FRAMES.read_text(encoding="utf-8"))
BARE_ID_FRAMES = load_bare_id_frames()
ID_SLOT = re.compile(r"\{(commit|short|digest|uuid)\}")
COMMIT = re.compile("[0-9a-f]{40}")
WRITTEN_PAIRS = load_pairs()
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
SENTENCE_SHARE = 1.0  # sentence pairs per draw of the other kinds
BARE_ID_SHARE = 0.15  # terminal output with unnamed commits, digests and UUIDs, per draw
CODE_SHARE = 0.4  # code with short passwords, and look-alikes that hold none, per draw
UNCLEAR_SHARE = 0.24  # names that say nothing: the value stays a secret
DISTRACTED_SHARE = 0.4  # secrets with an ID's name elsewhere in the sentence
WRITTEN_SHARE = 0.7  # of those pairs, the share from sentence_pairs.json; the rest are composed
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


def sentence(picker: random.Random) -> tuple[str, list[str]]:
    """A sentence about a value that nothing names, and the ID names that fit its language."""
    kind = picker.random()
    if kind < 0.4:
        parts = [picker.choice(part) for part in (ENGLISH_WHO, ENGLISH_ACTS, ENGLISH_WHERE, ENGLISH_WHEN)]
        return " ".join(part for part in parts if part) + picker.choice([".", ".", "", "!"]), ID_NAMES
    if kind < 0.7:
        return picker.choice(ENGLISH_WHOLE), ID_NAMES
    if kind < 0.8:
        return "".join(picker.choice(part) for part in (CHINESE_WHO, CHINESE_WHEN, CHINESE_ACTS)), CHINESE_IDS
    if kind < 0.92:
        return picker.choice(CHINESE_WHOLE), CHINESE_IDS
    return picker.choice(OTHER_WHOLE), OTHER_IDS


def distracted(picker: random.Random, text: str) -> str:
    """The sentence with a clause that holds an ID's name but does not name the value."""
    if picker.random() < 0.6:
        return picker.choice(CLAUSES_BEFORE).format(n=picker.choice(ID_NAMES)) + text
    return text + picker.choice(CLAUSES_AFTER).format(n=picker.choice(ID_NAMES))


def sentence_value(picker: random.Random) -> str:
    """A value for a sentence. 40 hex characters are a git commit far more often than a secret."""
    made = token(picker)
    return sentence_value(picker) if COMMIT.fullmatch(made) else made


def sentence_pair(picker: random.Random, value: str) -> list[dict]:
    """One value in one sentence, where nothing names it and where an ID's name does."""
    if picker.random() < WRITTEN_SHARE:
        pair = picker.choice(WRITTEN_PAIRS)
        bare, named = pair["bare"], pair["named"]
    else:
        frame, id_names = sentence(picker)
        wrapped = picker.choice(WRAPS)
        article = picker.choice(["", "the "]) if id_names is not CHINESE_IDS else ""
        name = f"{article}{picker.choice(id_names)}{picker.choice([' ', ' ', ': '])}"
        bare, named = frame.replace("{v}", wrapped), frame.replace("{v}", name + wrapped)
    if picker.random() < DISTRACTED_SHARE:
        bare = distracted(picker, bare)
    return [row(picker, bare, value, True, {}), row(picker, named, value, False, {})]


def bare_id_rows(picker: random.Random) -> list[dict]:
    """Terminal output where no word names the commit, digest or UUID. One of its values is marked."""
    frame = picker.choice(BARE_ID_FRAMES)
    slots = list(ID_SLOT.finditer(frame))
    marked = picker.choice(slots)
    value = bare_id(picker, marked[1])
    fill = lambda text: ID_SLOT.sub(lambda slot: bare_id(picker, slot[1]), text)
    before, after = fill(frame[: marked.start()]), fill(frame[marked.end() :])
    text, start = surrounded(picker, before + value + after, len(before))
    return [{"text": text, "candidates": [{"start": start, "end": start + len(value), "target": 0.0, "weight": 1.0}]}]


def code_rows(picker: random.Random, faker) -> list[dict]:
    """Code with a password, code with a harmless value in such a place, and a code or password in a message."""
    rows, kinds = (
        [],
        ["secret", "secret", "harmless", "harmless_values", picker.choice(["codes", "passwords_in_prose"])],
    )
    for kind in kinds:
        frame = picker.choice([frame for frame in CODE_CONTRAST[kind] if CODE_SLOT.search(frame)])
        slots = list(CODE_SLOT.finditer(frame))
        marked, values = picker.choice(slots), code_values(picker, faker, CODE_CONTRAST)
        fill = lambda text, made=values: CODE_SLOT.sub(lambda slot: made[slot[1]], text)
        before, value, after = fill(frame[: marked.start()]), values[marked[1]], fill(frame[marked.end() :])
        text, start = surrounded(picker, before + value + after, len(before))
        candidate = {
            "start": start,
            "end": start + len(value),
            "target": float(not kind.startswith("harmless")),
            "weight": 1.0,
        }
        rows.append({"text": text, "candidates": [candidate]})
    return rows


def draw(picker: random.Random) -> list[dict]:
    kind, value = picker.random(), token(picker)
    if picker.random() < UNCLEAR_SHARE:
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
    """The rows of the first 2026.12 build and then the later pairs, so the earlier rows stay the same."""
    picker = random.Random(seed)
    rows = [made for _ in range(draws) for made in draw(picker)]
    for _ in range(int(draws * SENTENCE_SHARE)):
        rows += sentence_pair(picker, sentence_value(picker))
    for _ in range(int(draws * BARE_ID_SHARE)):
        rows += bare_id_rows(picker)
    english = seeded("en_US", picker)
    for _ in range(int(draws * CODE_SHARE)):
        rows += code_rows(picker, english)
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
