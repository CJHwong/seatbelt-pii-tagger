# /// script
# requires-python = ">=3.12"
# dependencies = ["torch>=2.2,<3", "transformers>=5,<6", "numpy"]
# ///
"""Train the judge on the made-up pairs. Under 2 minutes on an Apple M5 Pro.

usage: uv run --script train_judge.py [NAME] [SEED]   -> build/NAME.pt (defaults: release 21)

Run make_pairs.py first. It prints how many harmless values of pick.jsonl a cutoff removes
when it keeps 98%, 99% and 99.5% of the secrets. The hook's cutoff is 0.05.
"""

import json
import random
import sys
from pathlib import Path

import torch
from judge_lib import logits_of, start, warm_then_fall
from torch import nn

HERE = Path(__file__).parent
DATA = HERE.parents[1] / "data/synthetic/secret_judge"
BATCH, ENCODER_RATE, HEAD_RATE = 32, 3e-5, 1e-3
SURE, UNSURE = 0.97, 0.03  # softened targets: they keep the scores of clear cases off 0 and 1
KEPT_SHARES = (0.98, 0.99, 0.995)


def rows_of(name: str) -> list[dict]:
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def batches(rows: list[dict]) -> list[list[dict]]:
    """Batches of similar length, in random order, so little padding is computed."""
    random.shuffle(rows)
    pool = BATCH * 40
    ordered = [
        row for at in range(0, len(rows), pool) for row in sorted(rows[at : at + pool], key=lambda r: len(r["text"]))
    ]
    grouped = [ordered[at : at + BATCH] for at in range(0, len(ordered), BATCH)]
    random.shuffle(grouped)
    return grouped


def train(judge, tokenizer, rows: list[dict], device) -> None:
    grouped = batches(rows)
    groups = [
        {"params": judge.encoder.parameters(), "lr": ENCODER_RATE},
        {"params": judge.head.parameters(), "lr": HEAD_RATE},
    ]
    optimizer = torch.optim.AdamW(groups, weight_decay=0.01)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: warm_then_fall(step, len(grouped)))
    total = 0.0
    for batch in grouped:
        logits, seen = logits_of(judge, tokenizer, batch, device)
        targets = torch.tensor([SURE if candidate["target"] else UNSURE for candidate in seen], device=device)
        loss = nn.functional.binary_cross_entropy_with_logits(logits, targets)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()
        total += loss.item()
    print(f"mean loss {total / len(grouped):.4f} (lower is better)")


@torch.no_grad()
def report(judge, tokenizer, rows: list[dict], device) -> None:
    secrets, harmless = [], []
    for at in range(0, len(rows), 64):
        logits, seen = logits_of(judge, tokenizer, rows[at : at + 64], device)
        for chance, candidate in zip(torch.sigmoid(logits).tolist(), seen, strict=True):
            (secrets if candidate["target"] else harmless).append(chance)
    secrets.sort()
    for share in KEPT_SHARES:
        cutoff = secrets[int((1 - share) * len(secrets))]
        removed = sum(chance < cutoff for chance in harmless) / len(harmless)
        print(f"keep {share:.1%} of secrets: cutoff {cutoff:.3f}, harmless values removed {removed:.1%}")


def main() -> None:
    name = sys.argv[1] if len(sys.argv) > 1 else "release"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 21
    random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    judge, tokenizer = start()
    judge.to(device)
    train(judge, tokenizer, rows_of("train"), device)
    judge.eval()
    report(judge, tokenizer, rows_of("pick"), device)
    (HERE / "build").mkdir(exist_ok=True)
    torch.save(judge.state_dict(), HERE / "build" / f"{name}.pt")


if __name__ == "__main__":
    main()
