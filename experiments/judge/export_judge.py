# /// script
# requires-python = ">=3.12"
# dependencies = ["torch==2.7.0", "transformers>=5,<6", "numpy", "onnx", "onnxruntime>=1.17"]
# ///
"""Export a trained judge to the int8 graph the agent-seatbelt hook loads, and check it.

usage: uv run --script export_judge.py [NAME]   build/NAME.pt -> build/NAME/judge.int8.onnx

The graph reads one text and one value: input_ids, attention_mask, and the value's first and
last token. It answers P(secret). The check scores pick.jsonl with PyTorch and with the
graph, and fails when more than 1 in 100 decisions at the hook's cutoff differ.
"""

import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime
import torch
from judge_lib import encode, start
from onnxruntime.quantization import QuantType, quantize_dynamic

HERE = Path(__file__).parent
PICK = HERE.parents[1] / "data/synthetic/secret_judge/pick.jsonl"
CUTOFF = 0.05  # KEEP_FROM in the hook's detectors/secret_judge.py
CHECKED, MAX_CHANGED = 1000, 0.01


class OneValue(torch.nn.Module):
    """The judge for one row and one value, with tensor inputs only."""

    def __init__(self, judge):
        super().__init__()
        self.judge = judge

    def forward(self, input_ids, attention_mask, first, last):
        hidden = self.judge.encoder(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state[0]
        at = torch.arange(hidden.shape[0])
        inside = ((at >= first) & (at <= last)).to(hidden.dtype)[:, None]
        mean = (hidden * inside).sum(0) / inside.sum()
        return torch.sigmoid(self.judge.head(torch.cat([hidden[first[0]], hidden[last[0]], mean])))


def export(judge, out: Path) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    ids = torch.ones((1, 20), dtype=torch.int64)
    torch.onnx.export(
        OneValue(judge).eval(),
        (ids, torch.ones_like(ids), torch.tensor([3]), torch.tensor([6])),
        str(out / "judge.onnx"),
        input_names=["input_ids", "attention_mask", "first", "last"],
        output_names=["p"],
        dynamic_axes={"input_ids": {1: "n"}, "attention_mask": {1: "n"}},
        opset_version=17,
        dynamo=False,
    )
    graph = out / "judge.int8.onnx"
    quantize_dynamic(str(out / "judge.onnx"), str(graph), weight_type=QuantType.QInt8, per_channel=True)
    return graph


@torch.no_grad()
def check(judge, tokenizer, graph: Path) -> None:
    session = onnxruntime.InferenceSession(str(graph), providers=["CPUExecutionProvider"])
    with open(PICK, encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle][:CHECKED]
    changed, largest = 0, 0.0
    for row in rows:
        encoded, [(_, first, last)], _ = encode(tokenizer, [row])
        ids, mask = encoded["input_ids"], encoded["attention_mask"]
        expected = torch.sigmoid(judge(ids, mask, [(0, first, last)])).item()
        feed = {"input_ids": ids.numpy(), "attention_mask": mask.numpy()}
        feed |= {"first": np.array([first]), "last": np.array([last])}
        got = float(session.run(None, feed)[0][0])
        largest = max(largest, abs(expected - got))
        changed += (expected < CUTOFF) != (got < CUTOFF)
    print(f"{graph.name}: {len(rows)} values, {changed} decisions differ, largest score difference {largest:.3f}")
    if changed > MAX_CHANGED * len(rows):
        raise SystemExit("the int8 graph does not match the trained judge")


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "release"
    judge, tokenizer = start()
    judge.load_state_dict(torch.load(HERE / "build" / f"{name}.pt", map_location="cpu"))
    judge.encoder.config._attn_implementation = "eager"  # the exporter cannot trace the default one
    judge.eval()
    check(judge, tokenizer, export(judge, HERE / "build" / name))


if __name__ == "__main__":
    main()
