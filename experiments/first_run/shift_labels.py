# /// script
# requires-python = ">=3.12"
# dependencies = ["torch>=2.2,<3"]
# ///
"""Lower or raise how readily a trained run tags one type, and save the result as a new run.

usage: uv run --script shift_labels.py RUN NEW_RUN TYPE=SHIFT [TYPE=SHIFT ...]

A shift adds to the bias of the type's four tags, so it moves recall and false alarms of that
type together and leaves every other weight alone. The first build of 2026.12 used person=-0.4771
and username=-0.8403. They were fitted on private windows, so that the run flags about as
many names as 2026.10; the username value was then raised by 2 on purpose (it was -2.8403).
"""

import json
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parents[1] / "scripts")]

from prep_lib import TYPES

BIAS = "classifier.bias"


def tag_positions(label: str) -> range:
    """The class indices of a type's B-, I-, E- and S- tags. Class 0 is O."""
    first = 1 + 4 * list(TYPES).index(label)
    return range(first, first + 4)


def shifted(state: dict, shifts: dict[str, float]) -> dict:
    bias = state[BIAS].clone()
    for label, shift in shifts.items():
        bias[list(tag_positions(label))] += shift
    return {**state, BIAS: bias}


def main() -> None:
    if len(sys.argv) < 4:
        raise SystemExit(__doc__)
    run, new_run = (HERE / "runs" / name for name in sys.argv[1:3])
    shifts = {label: float(value) for label, value in (pair.split("=") for pair in sys.argv[3:])}
    [checkpoint] = sorted(run.glob("model-step*.pt"), key=lambda path: int(path.stem.split("step")[1]))[-1:]
    if new_run.exists() and "shifted_from" not in json.loads((new_run / "run.json").read_text()):
        raise SystemExit(f"{new_run.name} is a trained run; pick another name")
    new_run.mkdir(parents=True, exist_ok=True)
    torch.save(shifted(torch.load(checkpoint, map_location="cpu"), shifts), new_run / checkpoint.name)
    recipe = json.loads((run / "run.json").read_text())
    (new_run / "run.json").write_text(json.dumps({**recipe, "shifted_from": run.name, "label_shifts": shifts}))
    print(f"{new_run.name}: {shifts}")


if __name__ == "__main__":
    main()
