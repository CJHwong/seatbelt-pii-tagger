# Release 2026.12.1: secrets in plain sentences

2026.12 missed secrets that 2026.10 found: a random value in an ordinary sentence, with no word such as "key" beside it. This release finds them again, and it keeps the drop in false secret warnings. Use it in place of 2026.12.

## What was wrong

In the training rows, a secret nearly always stood beside its name (`api_key = ...`). So both models of 2026.12 took "nothing names it" as "harmless". In "The admin page showed X only once", 2026.12 found almost no secret. No set in the 2026.12 tables holds such sentences, so the loss was not seen before release.

## What changed

1. **Sentence pairs.** 559 made-up sentences in two forms: "Swap out X before Friday" and "Swap out build X before Friday". Both forms hold the same random value, so the words decide. Languages: English, Chinese and a few others.
2. **Unnamed IDs in terminal output.** Listings with commits, digests and UUIDs that no word names. Without them, the retrained tagger flagged every git listing.
3. **The tagger starts again from the 2026.10 recipe.** It adds only the new rows. The `digit_contrast` and `field_contrast` rows and the extra private rows of 2026.12 are out, and so are its shifts on `person` and `username`.
4. **The judge** trains on the same new rows, plus secrets that stand near an ID's name which does not name them.
5. **A lower cutoff.** The hook drops a secret when the judge gives it a chance below 0.05. In 2026.12 it was 0.1.

## Results

The sentence test is `experiments/judge/sentence_test.py`: 240 sentences, 6 shapes of values, 4,320 values. A separate writer made the sentences, and no choice for this release used them.

| set | metric | 2026.10 | 2026.12 | 2026.12.1 |
|---|---|---|---|---|
| Sentence test | secrets found ↑ | 0.928 | 0.820 | **0.943** |
| Sentence test | harmless IDs flagged ↓ | 0.753 | 0.321 | **0.107** |
| CredData (secrets in public code) | typed F1 ↑ | 0.809 | **0.834** | 0.812 |
| CredData | clean lines flagged, of 1,000 ↓ | 155 | 153 | **127** |
| Secrets suite, 4 sets | mean typed F1 ↑ | 0.942 | **0.945** | 0.941 |
| Secrets suite, 7 sets | clean rows flagged, of 1,761 ↓ | 425 | 401 | **378** |
| Our core suite, 8 sets | mean typed F1 ↑ | 0.941 | **0.942** | 0.937 |
| Our core suite | clean rows flagged, of 574 ↓ | **101** | 104 | 111 |
| tw_bench (Taiwanese) | typed F1 ↑ | **0.847** | 0.840 | 0.844 |
| tw_bench | clean rows flagged, of 40 ↓ | 12 | 16 | **9** |
| Names in public text, 7 sets | mean person recall ↑ | **0.475** | 0.416 | 0.422 |
| Weibo | person recall ↑ | 0.434 | 0.416 | **0.478** |
| WNUT-17 | person recall ↑ | **0.485** | 0.438 | 0.415 |
| transcript_dev (private) | F1 ↑ | **0.752** | 0.742 | 0.728 |
| transcript_test (private) | F1 ↑ | 0.750 | 0.735 | **0.766** |

↑ means higher is better, ↓ lower is better. All three columns run with the rule chain. The last two add the judge. On the sentence test, the lead over 2026.10 in secrets found is inside the noise (95% interval, resampled by sentence: -2.1 to +4.6 points). The drop in flagged IDs is not.

On 8,892 private texts from the author's coding-agent sessions, the number that warn on a secret or an account number is 137 with the 2026.10 model, 93 with 2026.12 and 105 with 2026.12.1. All three ran with the current rules.

## What got worse

- **Secrets in code.** On another sample of CredData, 2026.12.1 finds 76.9% of the real credentials. 2026.12 finds 79.1% and 2026.10 finds 77.7%.
- **Names, against 2026.10.** On our labelled sets, the release finds 95% to 96% of private names, and 2026.10 finds 97% to 98%.

## Which sets steered this release

CredData, the private session texts and an earlier set of blind sentences picked the tagger, the training rows of the judge and the cutoff. Their scores are optimistic. The sentence test above ran once, after every choice was fixed.
