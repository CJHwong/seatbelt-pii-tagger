"""The judge: the tagger's encoder and a small head that reads one candidate value in its text.

The head sees the hidden states of the value's first token and last token, and the mean over
all its tokens. It answers how likely the value is a secret.
"""

import torch
from torch import nn
from transformers import BertForTokenClassification, BertModel, PreTrainedTokenizerFast

# The judge starts from the encoder of the earlier tagger release.
START_REPO = "CJHwong/seatbelt-pii-tagger"
START_REVISION = "2026.10"
MAX_TOKENS = 512
WARMUP = 0.05


class Judge(nn.Module):
    def __init__(self, encoder: BertModel):
        super().__init__()
        self.encoder = encoder
        size = encoder.config.hidden_size
        self.head = nn.Sequential(nn.Linear(3 * size, size), nn.GELU(), nn.Linear(size, 1))

    def forward(self, ids, mask, spans: list[tuple[int, int, int]]) -> torch.Tensor:
        """One logit per (row, first token, last token)."""
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        parts = [torch.cat([hidden[r, a], hidden[r, b], hidden[r, a : b + 1].mean(0)]) for r, a, b in spans]
        return self.head(torch.stack(parts)).squeeze(-1)


def start() -> tuple[Judge, PreTrainedTokenizerFast]:
    """An untrained head on the released tagger's encoder, and the tagger's tokenizer."""
    tagger = BertForTokenClassification.from_pretrained(START_REPO, revision=START_REVISION)
    return Judge(tagger.bert), PreTrainedTokenizerFast.from_pretrained(START_REPO, revision=START_REVISION)


def token_range(offsets: list[tuple[int, int]], start: int, end: int) -> tuple[int, int] | None:
    """First and last token that cover any of [start, end); special tokens carry (0, 0)."""
    inside = [i for i, (a, b) in enumerate(offsets) if b > a and a < end and start < b]
    return (inside[0], inside[-1]) if inside else None


def encode(tokenizer, rows: list[dict]) -> tuple[dict, list[tuple[int, int, int]], list[dict]]:
    """The encoded rows, the token range of each candidate inside MAX_TOKENS, and those candidates."""
    encoded = tokenizer(
        [row["text"] for row in rows],
        truncation=True,
        max_length=MAX_TOKENS,
        padding=True,
        return_offsets_mapping=True,
        return_tensors="pt",
    )
    spans, seen = [], []
    for index, row in enumerate(rows):
        offsets = encoded["offset_mapping"][index].tolist()
        for candidate in row["candidates"]:
            found = token_range(offsets, candidate["start"], candidate["end"])
            if found:
                spans.append((index, *found))
                seen.append(candidate)
    return encoded, spans, seen


def logits_of(judge: Judge, tokenizer, rows: list[dict], device) -> tuple[torch.Tensor, list[dict]]:
    encoded, spans, seen = encode(tokenizer, rows)
    return judge(encoded["input_ids"].to(device), encoded["attention_mask"].to(device), spans), seen


def warm_then_fall(step: int, total: int) -> float:
    """The learning-rate factor: linear up over the first steps, then linear down to 0."""
    warm = max(1, int(WARMUP * total))
    return min((step + 1) / warm, max(0.0, (total - step) / (total - warm)))
