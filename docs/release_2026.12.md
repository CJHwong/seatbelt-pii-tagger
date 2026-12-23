# Release 2026.12: what changed since 2026.10

This release finds more short passwords in code, and it gives fewer false secret warnings than 2026.10. It stays level with 2026.10 on names, phones and addresses. It adds a second small model, the judge. It is not better everywhere: see [What got worse](#what-got-worse).

> **This build replaces two earlier ones.** The first build of 2026.12 (22 December 2026) missed many secrets in plain sentences. A build named 2026.12.1 (23 December 2026) fixed that, but it found fewer secrets in code. The tag `2026.12` now points at this build, and the name 2026.12.1 is gone. agent-seatbelt v1.2.4 and v1.2.5 pin the earlier builds by commit (`99e876aaba8e4ccf898d7daa65e16e53edacdc38` and `38eda400a7d2d744e59a9c3c1b3715ce76355a8e`), so they still work.

## What is new

1. **A judge.** The tagger flags a value by its shape, so a request ID and an API key look the same to it. The judge reads the text around the value and answers how likely it is a secret. The hook drops a secret when that chance is below 0.1.
   - It can only drop a finding. It never adds one.
   - It never reads a finding that a rule also made.
   - Every doubt keeps the finding: an error, a window it cannot read, and every finding after the first 32 of a text.
   - It is the tagger's encoder with a small head, 36 MB as an int8 graph, about 3 ms per value on an Apple M5 Pro.
2. **Two new training sources**, all made up by scripts:
   - `sentence_contrast`: "Swap out X before Friday" and "Swap out build X before Friday", with the same random value. The words decide, not the shape.
   - `code_contrast`: short passwords in many code and config formats, look-alikes that hold no secret, and Chinese names in chat.
3. **An average of four tagger copies.** One copy trains on the 2026.10 recipe. Three copies add the new sources. The release is the weighted mean of their weights, 9 to 1 to 1 to 1. The average keeps the 2026.10 level on names, phones and addresses, and it takes the short passwords from the three copies. It costs no more to run than one copy.
4. **Score cuts on six types.** The hook drops a finding below these scores: phone 0.9, address, email, URL and username 0.5, person 0.3.

## Results on a test that no choice had used

A separate writer made 1,200 sentences and snippets. I ran the test once, after every choice was fixed. Real and harmless CredData lines that no choice had used are part of it.

| what | 2026.10 | first 2026.12 | 2026.12.1 | this release | against 2026.10 |
|---|---|---|---|---|---|
| Short passwords in code found ↑ | 47.0% | 53.9% | 44.8% | **59.2%** | better |
| Harmless IDs in sentences flagged ↓ | 77.4% | 44.0% | **14.5%** | 19.2% | better |
| Harmless code snippets flagged ↓ | 9.7% | 9.3% | 9.0% | **6.7%** | better |
| Secrets in sentences found ↑ | 95.8% | 88.8% | **98.0%** | 97.4% | level |
| Harmless CredData lines flagged ↓ | 7.7% | 8.2% | 7.3% | **6.4%** | level |
| Real CredData secrets found ↑ | 76.5% | **77.1%** | 74.8% | 75.7% | level |
| Long tokens in code found ↑ | **94.6%** | 92.6% | 89.0% | 92.2% | level |
| Chinese names found ↑ | 99.3% | 98.1% | 98.7% | **99.8%** | level |
| English names found ↑ | 99.7% | 97.8% | 99.0% | **99.8%** | level |
| Everyday messages flagged, any type ↓ | 15.5% | **12.5%** | 16.0% | 16.5% | level |

↑ means higher is better, ↓ lower is better. "Level" means that the 95% interval of the difference holds zero, resampled by example.

## Results on the benchmarks

Both columns run with the rule chain. The 2026.12 column adds the judge.

| set | metric | 2026.10 | 2026.12 |
|---|---|---|---|
| CredData (secrets in public code) | typed F1 ↑ | 0.809 | **0.814** |
| CredData | clean lines flagged, of 1,000 ↓ | 155 | **123** |
| Secrets suite, 4 sets | mean typed F1 ↑ | 0.942 | **0.947** |
| Secrets suite, 7 sets | clean rows flagged, of 1,761 ↓ | 425 | **376** |
| Our core suite, 8 sets | mean typed F1 ↑ | 0.941 | **0.944** |
| Our core suite | clean rows flagged, of 574 ↓ | **101** | 110 |
| Sets the external systems publish, 3 sets | mean typed F1 ↑ | 0.898 | 0.898 |
| tw_bench (Taiwanese) | typed F1 ↑ | **0.847** | 0.843 |
| tw_bench | clean rows flagged, of 40 ↓ | **12** | 14 |
| zh_bench | any overlap F1 ↑ | **0.998** | 0.993 |
| wikinews_zhtw (Chinese news) | flags per 10,000 characters ↓ | **39.4** | 46.7 |
| Names in public text, 7 sets | mean person recall ↑ | 0.475 | **0.482** |
| Weibo | person recall ↑ | 0.434 | **0.487** |
| WNUT-17 | person recall ↑ | 0.485 | **0.524** |
| transcript_dev (private) | F1 ↑ | 0.752 | 0.752 |
| transcript_test (private) | F1 ↑ | 0.750 | **0.816** |
| Sentence test | secrets found ↑ | 0.928 | **0.937** |
| Sentence test | harmless IDs flagged ↓ | 0.753 | **0.143** |

`experiments/compare/runs/tables.md` holds every set and the external systems. The sentence test is `experiments/judge/sentence_test.py`.

On 8,892 private texts from the author's coding-agent sessions, 137 warn on a secret or an account number with the 2026.10 model, and 107 with this release. Both ran with the current rules.

## What got worse

- **Chinese news text.** The release raises 18% more flags than 2026.10 on wikinews_zhtw.
- **tw_bench and zh_bench.** F1 is 0.004 and 0.005 lower. The loss is small, but it is not chance.
- **Long tokens in code.** The release found 2 to 3 points fewer than 2026.10 in each of three tests. Each gap alone can be chance. All three together suggest a small real loss.
- **Our core suite.** 9 more of 574 clean rows are flagged. This can be chance.

It still misses 4 in 10 short passwords in code. transcript_test holds 26 values, so one value moves its recall by 0.038.

## Which sets steered this release

The benchmark scores are optimistic, because I looked at them while I chose the mix, the score cuts and the judge's cutoff. This holds for the suites, the sentence test, both transcript sets and the private session texts. Two earlier tests of the same kind as the test above also steered the choice, after their one run. Only the test that no choice had used steered nothing.

## Training

| | tagger, copy 1 | tagger, copies 2 to 4 | judge |
|---|---|---|---|
| starts from | the pruned MiniLM build | the same build | the encoder of tagger 2026.10 |
| extra rows | none: the 2026.10 recipe | `sentence-contrast:0.04`, `code-contrast:0.045` | 113,525 made-up rows |
| seed | 7 | 7, 99, 21 | 21 |
| weight in the average | 9 | 1 each | |

Most judge rows come in pairs. Both rows hold the same random value, and only the words beside it differ. `experiments/judge/make_pairs.py` writes the rows, and its output is the same on every run.

Training on MPS (Metal Performance Shaders) is not deterministic. A model retrained with `reproduce.sh` gives slightly different scores from the released one.

## Public and private data

The new tagger sources and the judge's rows are in the [data repository](https://huggingface.co/datasets/CJHwong/seatbelt-pii-tagger-data) at revision `2026.12`. Before release, 4,636 real values from the private sets were matched whole-word against them. No real secret, email, phone number, address or account number matched. The names and handles that matched come from Faker, a library that makes random names, or are common names. The 7,740 session rows are private, because the text around the faked values is real.
