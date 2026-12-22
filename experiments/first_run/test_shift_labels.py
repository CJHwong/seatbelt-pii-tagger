"""usage: uv run --with pytest --with torch pytest experiments/first_run/test_shift_labels.py"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from shift_labels import BIAS, TYPES, shifted, tag_positions


def test_only_the_named_types_move():
    state = {BIAS: torch.zeros(1 + 4 * len(TYPES)), "weight": torch.ones(2)}
    moved = shifted(state, {"username": -0.5})[BIAS]
    positions = list(tag_positions("username"))
    assert moved[positions].tolist() == [-0.5] * 4
    assert moved.sum().item() == -2.0
    assert state[BIAS].sum().item() == 0.0


def test_the_types_fill_every_class_after_outside():
    assert [at for label in TYPES for at in tag_positions(label)] == list(range(1, 1 + 4 * len(TYPES)))
