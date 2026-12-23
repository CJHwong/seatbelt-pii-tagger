# Release 2026.12: what changed since 2026.10

> Use [2026.12.1](release_2026.12.1.md) in place of this release. This one misses many secrets in plain sentences.

This release aims at one thing: fewer false secret warnings in coding-agent sessions, without losing real secrets. It adds a second small model, the judge. It is not better everywhere. It finds fewer names of public people, and slightly fewer usernames.

## What is new

1. **A judge.** The tagger flags a value by its shape, so a request ID and an API key look the same to it. The judge reads the text around the value and answers how likely it is a secret. The hook drops a secret when that chance is below 0.1.
   - It can only drop a finding. It never adds one.
   - It never reads a finding that a rule also made.
   - Every doubt keeps the finding: an error, a window it cannot read, and every finding after the first 32 of a text.
   - It is the tagger's encoder with a small head, 36 MB as an int8 graph, about 3 ms per value on an Apple M5 Pro.
2. **Two new training sources for the tagger**, all made up by scripts: `digit_contrast` (the same digit shapes as IDs and as business numbers) and `field_contrast` (locale cookies, language tags, git hashes and code identifiers next to real personal data in the same frame).
3. **More private session rows**: 14,481, against 7,740. LLM judges labelled them, and every judged value is a fake. They are not public.
4. **Shifts on two types.** The bias of `person` is lowered by 0.4771 and that of `username` by 0.8403 (`experiments/first_run/shift_labels.py`).

## Results against 2026.10

Both releases run with the same rule chain. The 2026.12 column adds the judge.

| set | metric | 2026.10 | 2026.12 |
|---|---|---|---|
| CredData (secrets in public code) | typed F1 ↑ | 0.809 | **0.834** |
| CredData | precision ↑ | 0.726 | **0.772** |
| CredData | recall ↑ | **0.915** | 0.906 |
| CredData | clean lines flagged, of 1,000 ↓ | 155 | **153** |
| Secrets suite, 4 sets | mean typed F1 ↑ | 0.942 | **0.945** |
| Secrets suite, 7 sets | clean rows flagged, of 1,761 ↓ | 425 | **401** |
| Our core suite, 8 sets | mean typed F1 ↑ | 0.941 | **0.942** |
| Our core suite | clean rows flagged, of 574 ↓ | **101** | 104 |
| tw_bench (Taiwanese) | typed F1 ↑ | **0.847** | 0.840 |
| tw_bench | clean rows flagged, of 40 ↓ | **12** | 16 |
| zh_bench | any overlap F1 ↑ | **0.998** | 0.995 |
| Names in public text, 7 sets | mean person recall ↑ | **0.475** | 0.416 |
| Weibo | person recall ↑ | **0.434** | 0.416 |
| WNUT-17 | person recall ↑ | **0.485** | 0.438 |
| transcript_dev (private) | F1 ↑ | **0.752** | 0.742 |
| transcript_dev | recall ↑ | **0.714** | 0.696 |
| transcript_test (private) | F1 ↑ | **0.750** | 0.735 |

↑ means higher is better, ↓ lower is better. `experiments/compare/runs/tables.md` holds every set.

## Reading

- **Without the judge, the tagger alone is no step forward on these sets.** It flags more clean CredData lines than 2026.10 did (183 against 155). The judge brings that to 153 and raises precision.
- **Names got worse.** Mean person recall on text about public people falls from 0.475 to 0.416. These sets mark public figures, which the guideline does not call personal data. But Weibo and WNUT-17 fall too, so the loss is not only public figures. A user who needs names should compare both releases. Revision `2026.10` stays available.
- **The transcript sets are small.** transcript_dev holds 168 values and transcript_test 26, so one value moves transcript_test recall by 0.038. In transcript_dev, one flagged value was never judged, and it counts as wrong here.

## Which sets steered this release

These scores are optimistic, because a decision used them:

- CredData, transcript_dev, and 2 private sets of live sessions picked the tagger copy (one of 5) and the username shift.
- The judge's cutoff was fixed on made-up rows. CredData and the private sets then chose between versions of its training rows and between training copies.

transcript_test and the sets the external systems publish steered nothing.

## Training

| | tagger | judge |
|---|---|---|
| starts from | the pruned MiniLM build, as 2026.10 | the encoder of tagger 2026.10 |
| rows | 1,162,167 in the build, 1,159,243 after the zh-Hans cap | 34,032 made-up rows |
| recipe | as 2026.10, plus `digit-contrast:0.03` and `field-contrast:0.03`, seed 99 | 1 pass, batch 32, AdamW at 3e-5 for the encoder and 1e-3 for the head, seed 21 |
| time on an Apple M5 Pro | 22 minutes | under 2 minutes |

Most judge rows come in pairs. Both rows hold the same random value in the same line, and only the name beside it differs: `session_token = "..."` against `request_id = "..."`. So the shape of the value cannot decide. `experiments/judge/make_pairs.py` writes the rows, and its output is the same on every run.

Training on MPS (Metal Performance Shaders) is not deterministic. A judge retrained with these scripts gives slightly different scores from the released one.

## Public and private data

The two tagger sources and the judge's rows are in the [data repository](https://huggingface.co/datasets/CJHwong/seatbelt-pii-tagger-data) at revision `2026.12`. Before release, 4,636 real values from the private sets were matched whole-word against them. No real secret, email, phone number, address or account number matched. The names and handles that matched come from Faker, a library that makes random names. The session rows are private, because the text around the faked values is real.
