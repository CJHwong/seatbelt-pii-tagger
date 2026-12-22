"""Tests for the judge's made-up rows and its network.

usage: uv run --with pytest --with torch --with transformers pytest experiments/judge
"""

import sys
from pathlib import Path

import pytest
import torch
from transformers import BertConfig, BertModel

sys.path.insert(0, str(Path(__file__).parent))
import make_pairs
from judge_lib import Judge, token_range, warm_then_fall


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    return make_pairs.build(400, seed=1)


def value_of(row: dict) -> str:
    [candidate] = row["candidates"]
    return row["text"][candidate["start"] : candidate["end"]]


def test_every_candidate_marks_a_value_and_no_slot_is_left(rows):
    for row in rows:
        assert value_of(row).strip()
        assert make_pairs.SLOT not in row["text"]


def test_the_same_value_appears_as_a_secret_and_as_harmless(rows):
    secrets = {value_of(row) for row in rows if row["candidates"][0]["target"] == 1.0}
    harmless = {value_of(row) for row in rows if row["candidates"][0]["target"] == 0.0}
    assert len(secrets & harmless) > 200


def test_a_seed_gives_the_same_rows_every_time(rows):
    assert make_pairs.build(400, seed=1) == rows


def test_no_name_is_both_a_secret_and_an_id():
    assert not set(make_pairs.SECRET_NAMES) & set(make_pairs.ID_NAMES)


def test_token_range_skips_special_tokens_and_text_past_the_window():
    offsets = [(0, 0), (0, 3), (3, 6), (7, 9), (0, 0)]
    assert token_range(offsets, 2, 5) == (1, 2)
    assert token_range(offsets, 20, 25) is None


def test_the_judge_gives_one_logit_per_value():
    config = BertConfig(vocab_size=8, hidden_size=12, num_hidden_layers=1, num_attention_heads=2, intermediate_size=8)
    judge = Judge(BertModel(config, add_pooling_layer=False)).eval()
    ids = torch.ones((2, 6), dtype=torch.long)
    assert judge(ids, torch.ones_like(ids), [(0, 1, 2), (0, 4, 4), (1, 0, 5)]).shape == (3,)


def test_the_learning_rate_rises_then_falls_to_zero():
    factors = [warm_then_fall(step, 100) for step in range(101)]
    assert factors[0] < factors[4] == 1.0 > factors[50] > factors[100] == 0.0
