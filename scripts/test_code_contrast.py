import json
import random

import pytest

faker = pytest.importorskip("faker")

from code_contrast import FRAMES, SLOT, fill, generate

COUNTS = {"secret": 300, "harmless": 200, "messages": 50, "names": 100}


@pytest.fixture(scope="module")
def frames():
    return json.loads(FRAMES.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def rows(frames):
    return generate(frames, COUNTS, random.Random(1))


def test_every_span_covers_its_value(rows):
    assert all(row["text"][s["start"] : s["end"]] == s["value"] for row in rows for s in row["spans"])


def test_each_kind_gives_its_label(rows):
    labels = [{span["label"] for span in row["spans"]} for row in rows]
    assert labels.count({"secret"}) == COUNTS["secret"] + COUNTS["messages"]
    assert labels.count({"person"}) == COUNTS["names"]
    assert labels.count(set()) == COUNTS["harmless"]


def test_short_passwords_are_common(rows):
    lengths = [len(s["value"]) for row in rows for s in row["spans"] if s["label"] == "secret"]
    assert min(lengths) >= 3
    assert sum(length < 8 for length in lengths) > len(lengths) / 10


def test_only_secret_and_name_frames_hold_a_labelled_slot(frames):
    slots = {kind: {slot[1] for frame in frames[kind] for slot in SLOT.finditer(frame)} for kind in ("secret", "harmless", "harmless_values")}
    assert slots["secret"] <= {"p", "t"}
    assert not (slots["harmless"] | slots["harmless_values"]) & {"p", "t", "o"}


def test_a_repeated_slot_is_marked_each_time():
    text, spans = fill("-storepass {p} -keypass {p}", {"p": "abcd1"}, "secret", {"p"})
    assert text == "-storepass abcd1 -keypass abcd1"
    assert [text[s["start"] : s["end"]] for s in spans] == ["abcd1", "abcd1"]


def test_the_same_seed_gives_the_same_rows(frames, rows):
    assert generate(frames, COUNTS, random.Random(1)) == rows
