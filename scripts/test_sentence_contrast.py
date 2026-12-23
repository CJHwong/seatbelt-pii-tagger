import random
import re

from sentence_contrast import bare_id_row, generate, load_bare_id_frames, load_pairs, value

NAMES_A_SECRET = re.compile(
    r"\b(key|token|secret|password|passphrase|credential|auth)s?\b|密碼|金鑰|權杖|密码|密钥", re.IGNORECASE
)


def test_every_form_has_one_slot_and_the_two_forms_differ():
    for pair in load_pairs():
        assert pair["bare"].count("{v}") == pair["named"].count("{v}") == 1
        assert pair["bare"] != pair["named"]
        assert pair["script"] in {"latin", "zh-Hant", "zh-Hans"}


def test_no_bare_form_names_the_secret():
    assert not [pair["bare"] for pair in load_pairs() if NAMES_A_SECRET.search(pair["bare"])]


def test_the_two_forms_of_a_pair_hold_the_same_value():
    pairs = load_pairs()[:1]
    secret, harmless = sorted(generate(pairs, 2, random.Random(1)), key=lambda row: not row["spans"])
    [span] = secret["spans"]
    assert secret["text"][span["start"] : span["end"]] == span["value"]
    assert span["value"] in harmless["text"] and harmless["spans"] == []


def test_a_value_always_holds_a_digit():
    picker = random.Random(2)
    assert all(any(char.isdigit() for char in value(picker)) for _ in range(500))


def test_a_secret_never_has_the_shape_of_a_commit():
    picker = random.Random(3)
    assert not any(re.fullmatch("[0-9a-f]{40}", value(picker)) for _ in range(2_000))


def test_every_bare_id_frame_fills_all_its_slots():
    for frame in load_bare_id_frames():
        row = bare_id_row(frame, random.Random(4))
        assert row["spans"] == [] and not re.search(r"\{\w+\}", row["text"])
