# /// script
# requires-python = ">=3.12"
# dependencies = ["torch>=2.2,<3", "numpy"]
# ///
"""Average the weights of several runs into one checkpoint.

usage: uv run --script average.py NAME RUN=WEIGHT RUN=WEIGHT ...   -> runs/NAME/model-stepN.pt

The runs must start from the same base model and use the same vocabulary. The average costs
no more to run than one model. The release leans on the run trained without the contrast rows
(weight 9), which keeps names, phones and addresses at its level, and adds three runs trained
with them (weight 1 each), which bring the short passwords in code.
"""

import json
import shutil
import sys
from pathlib import Path

import torch

RUNS = Path(__file__).parent / "runs"


def average(states: list[dict[str, torch.Tensor]], weights: list[float]) -> dict[str, torch.Tensor]:
    """The weighted mean of every float tensor. Integer tensors come from the first state."""
    first, total = states[0], sum(weights)
    if any(state.keys() != first.keys() for state in states):
        raise ValueError("the runs do not have the same tensors")
    mean = {}
    for key, tensor in first.items():
        if not tensor.is_floating_point():
            mean[key] = tensor
            continue
        summed = sum(state[key].float() * (weight / total) for state, weight in zip(states, weights, strict=True))
        mean[key] = summed.to(tensor.dtype)
    return mean


def final_checkpoint(run: str) -> Path:
    return max((RUNS / run).glob("model-step*.pt"), key=lambda path: int(path.stem.removeprefix("model-step")))


def main() -> None:
    name, *parts = sys.argv[1:]
    weights = {run: float(weight) for run, weight in (part.split("=") for part in parts)}
    builds = {run: json.loads((RUNS / run / "run.json").read_text())["build"] for run in weights}
    if len(set(builds.values())) != 1:
        raise ValueError(f"the runs use different vocabularies: {builds}")
    checkpoints = [final_checkpoint(run) for run in weights]
    states = [torch.load(path, map_location="cpu") for path in checkpoints]
    out = RUNS / name
    out.mkdir(parents=True, exist_ok=True)
    torch.save(average(states, list(weights.values())), out / checkpoints[0].name)
    shutil.copy(checkpoints[0].parent / "run.json", out / "run.json")
    print(name, weights)


if __name__ == "__main__":
    main()
