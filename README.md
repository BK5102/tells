# Tells

[![ci](https://github.com/BK5102/tells/actions/workflows/ci.yml/badge.svg)](https://github.com/BK5102/tells/actions/workflows/ci.yml)

**Does a pretrained time series model help catch fraud and money laundering when analysts can only review a small, fixed number of cases each day?** Tells answers that with an evaluation built to catch cheating, and every choice in it is written down with its reason and its limits.

In poker, a "tell" is a small behavior that gives away a hidden hand. A stolen card or a mule account gives off tells too: odd timing, odd amounts, a sudden change in rhythm. Tells tests whether a time series foundation model (TSFM), a model pretrained on millions of time series, can read those tells from an account's history and add value on top of the checklist-plus-tree-model approach banks use today.

> **Status (2026-11-22): complete.** The honest-exam toolkit (the Cleanroom, released as `cleanroom-v0.1`, extended for the sibling projects in `cleanroom-v0.2`), the contestants, the label-permutation control, SHAP explanations, the report generator, and the agent's tools, loop, and critic are built and tested (299 tests). Three sealed tests are done, each scored once under its lock; releases are tagged `v0.1` and `v0.2`. One live agent run was made on 2026-11-22; its Critic rejected the draft, and both are kept in `docs/agent-live-run/`. On 2026-12-28 the time-split code was improved after an [outside review by Grok](#improved-with-an-outside-review-by-grok). Two optional owner steps remain (the Kaggle checksum comparison and a terminal recording), each one command in [`docs/runbook.md`](docs/runbook.md).

## Results at a glance

**v0.1:** adding IBM's TTM summaries of each account's history to the bank-style model gave no detectable gain on either sealed test (AMLWorld HI-Small +0.1 points [-1.6, +1.9]; TabFormer +2.0 [-0.6, +5.0]). **v0.2**, pre-registered on fresh data (AMLWorld LI-Small): adding Chronos-Bolt-tiny caught 3.2 points more newly bad accounts on their first bad day at the same review budget (24.0% against 20.7%, [+1.1, +5.4], Holm p 0.016), while TTM with recent pooling gave no detectable gain (+0.8 [-1.2, +2.8]). It is one model on one synthetic dataset; the caveats are below and in [`docs/findings.md`](docs/findings.md).

## The problem in one paragraph

Fraud is rare (about 1 in 1,000 transactions here), so "accuracy" is meaningless: a model that says "everything is fine" is 99.9% accurate and useless. Analysts can only open a small share of cases per day. So the real question is: **of the accounts that just went bad, how many land inside today's review queue?** Tells measures exactly that, on the day each account first goes bad, because that catch is what stops further losses.

## The idea in one diagram

```mermaid
flowchart LR
    subgraph C1["PART A: WHAT IS IT?"]
        direction TB
        A["<b>1. TIME SERIES</b><br/>Numbers recorded in order over time<br/><i>Like: your phone's daily step count,<br/>or the line on a heart monitor</i>"]
        B["<b>2. FORECASTING</b><br/>Use the past to guess the next values<br/><i>Like: a weather forecast.<br/>Past temperatures in, tomorrow's temperature out</i>"]
        C["<b>3. BASELINE</b><br/>The laziest sensible guess, e.g. tomorrow = today<br/><i>Like: guessing 'it will be like yesterday'.<br/>A fancy model only counts if it beats this</i>"]
        D["<b>4. FOUNDATION MODEL (TSFM)</b><br/>One big model pre-trained on millions of different<br/>time series, then pointed at a brand new one<br/><i>Like: a doctor who has read a million patient charts,<br/>versus one who only ever studied a single patient</i>"]
        A --> B
        B --> C
        C --> D
    end
    subgraph C2["PART B: HOW DO YOU USE IT, AND HOW DO YOU GRADE IT?"]
        direction TB
        E{"<b>5. THREE WAYS TO USE IT</b>"}
        E1["<b>Zero-shot</b><br/>Ask it cold, no extra training<br/><i>Like: asking the doctor about a new patient<br/>with no extra briefing</i>"]
        E2["<b>Fine-tune</b><br/>Give it a short extra course on your data<br/><i>Like: a week of specialty training</i>"]
        E3["<b>Frozen embeddings</b><br/>Keep only its summary of the data and feed<br/>that summary to a simpler model<br/><i>Like: using the doctor's written notes as<br/>inputs to your own checklist</i>"]
        F["<b>6. EVALUATION</b><br/>Grading the model: how good is it, really?<br/><i>Like: an exam. The exam is only fair if<br/>the student has not seen the answers</i>"]
        G["<b>CHEAT 1: LEAKAGE</b><br/>The model is shown information from the future<br/><i>Like: a student who saw the answer key</i>"]
        H["<b>CHEAT 2: CONTAMINATION</b><br/>The test data was already inside the model's<br/>giant pre-training dataset<br/><i>Like: the exam questions were printed in the textbook</i>"]
        I["<b>HONEST EXAM</b><br/>Test only on dates AFTER every model's training cutoff.<br/>Beat the baselines. Check the win is not luck.<br/>Measure what it is worth in real decisions.<br/><i>Like: a sealed exam written after class ended</i>"]
        E --> E1
        E --> E2
        E --> E3
        E1 --> F
        E2 --> F
        E3 --> F
        F --> G
        F --> H
        G --> I
        H --> I
    end
    subgraph C3["PART C: WHO RUNS THE TEST?"]
        direction TB
        J["<b>7. AI AGENTS</b><br/>An LLM that uses tools in a loop to finish multi-step work<br/><b>Harness</b> = the lab bench and rulebook it works inside<br/><b>Orchestration</b> = a manager handing steps to specialist workers<br/><i>Like: a careful intern with a checklist who runs the<br/>experiments overnight. You review the write-up</i>"]
        K["<b>THIS REPO'S JOB</b><br/>Use an agent to run the honest exam on a<br/>real-money problem and produce a report<br/>a skeptical person could audit"]
        J --> K
    end
    C1 --> C2
    C2 --> C3
    classDef concept fill:#e8f1ff,stroke:#2b6cb0,color:#102a43;
    classDef warn fill:#ffe8e8,stroke:#c53030,color:#4a1010;
    classDef good fill:#e6f7ec,stroke:#2f855a,color:#0f3d24;
    classDef goal fill:#fff4d6,stroke:#b7791f,color:#4a3200;
    class A,B,C,D,E,E1,E2,E3,F,J concept;
    class G,H warn;
    class I good;
    class K goal;
```

## How the exam is kept honest

```mermaid
flowchart LR
    R["<b>Raw data</b><br/>events with timestamps<br/><i>Like: a long ledger,<br/>oldest entry first</i>"]
    S["<b>Time split</b><br/>Train on the past.<br/>Leave a gap.<br/>Test only on the future<br/><i>Like: study the textbook,<br/>then sit the exam next term</i>"]
    L["<b>Sealed envelope</b><br/>Lock the test plan and a hash of it<br/>BEFORE looking at any score<br/><i>Like: pre-registering a<br/>science experiment</i>"]
    M["<b>Contestants</b><br/>1. Lazy baseline<br/>2. Strong classic model<br/>3. TSFM zero-shot<br/>4. TSFM + classic model<br/><i>Like: a race with a<br/>walker as the control</i>"]
    P["<b>Contamination probe</b><br/>Does the model do suspiciously<br/>better on dates it may have seen?<br/><i>Like: checking if the student<br/>aced only the old questions</i>"]
    T["<b>Is it luck?</b><br/>Statistical tests + multiple-comparison correction<br/><i>Like: a coin that lands heads<br/>3 times is not magic</i>"]
    D["<b>What is it worth?</b><br/>Money-style metric for the domain<br/><i>Like: not 'how accurate',<br/>but 'how many dollars saved'</i>"]
    O["<b>Audit-ready report</b><br/>Numbers, plots, caveats,<br/>and what was NOT tested"]

    R --> S --> L --> M --> P --> T --> D --> O

    classDef step fill:#e8f1ff,stroke:#2b6cb0,color:#102a43;
    classDef lock fill:#fff4d6,stroke:#b7791f,color:#4a3200;
    classDef out fill:#e6f7ec,stroke:#2f855a,color:#0f3d24;
    class R,S,M,P,T,D step;
    class L lock;
    class O out;
```

| Safeguard | What it does | Why | Proven by |
|---|---|---|---|
| Time split with a gap | Train on the past, skip a gap, test on the future | A model is used on the future; the gap stands in for the delay before fraud is reported | `cleanroom.split`; a test smuggles a test row into training and confirms it is caught |
| Past-only features | Every feature uses only strictly earlier transactions; same-minute transactions never see each other | At scoring time, later transactions do not exist | `cleanroom.pastonly` rebuilds features from data cut at each probe and demands an exact match; a planted bug was caught |
| Canary | Every run plants two cheats (a peek at the next transaction, a peek at the next label) and refuses to report unless both are caught | Proves the leak checks work on the data being reported | `cleanroom.canary`; it exposed its own blind spot on the first day |
| Sealed envelope | The plan is hashed and committed before any test score exists; test scoring refuses without it; every test run is counted | Nobody can change the split or metric after seeing results | `cleanroom.lock`; an edited lock file is rejected |
| Luck check | Paired bootstrap over whole accounts, Holm and Benjamini-Hochberg corrections | A win must be bigger than chance, and an account's days belong together | `cleanroom.bootstrap`, `cleanroom.stats` |
| Provenance | Every result stores config hash, git commit, data checksum, library versions; every run is logged forever | Every number must trace back to exact inputs, and runs that did not help stay on record | `cleanroom.provenance`, `artifacts/runs/index.jsonl` |

The Cleanroom is a separate, domain-neutral package so the sibling projects, [Reserve](https://github.com/BK5102/reserve) (credit risk) and [Culprit](https://github.com/BK5102/culprit) (payments), sit the same exam: `uv add "cleanroom @ git+https://github.com/BK5102/tells@cleanroom-v0.2#subdirectory=packages/cleanroom"`.

## Data, and why these two datasets

| Role | Dataset | Why it is here | Its main limit |
|---|---|---|---|
| **Main test** | [AMLWorld](https://arxiv.org/abs/2306.16424) HI-Small: synthetic money laundering, 5.08 million transfers, 515,088 accounts, 10 usable days | The bank-style model is far from perfect here, so a TSFM gain can show. It is the benchmark a [published TSFM paper](https://arxiv.org/html/2610.29667v1) used. Accounts have short histories (median 9 events before laundering) | Only ten usable days; the last days of the file are an artifact and are removed |
| **Long-history test** | [IBM TabFormer](https://github.com/IBM/TabFormer): synthetic card transactions, 24.4 million, 6,139 cards, 1991 to 2020 | Cards have years of history (median 1,493 transactions before the first fraud), the opposite case | The bank-style model is near the ceiling, so its headline uses the tightest budget |

IEEE-CIS, PaySim, and Sparkov were measured and set aside: IEEE-CIS and PaySim have no usable account histories (the median account appears once), and Sparkov is another card simulator. Evidence: [`docs/data-fit.md`](docs/data-fit.md).

## How a result is scored

- **Unit:** an account-day case, one per account per active day, scored by its most suspicious transaction that day. Analysts review accounts, not rows.
- **Budget:** a share of each day's cases: 0.1%, 0.5%, 1%, 2%, 5%. Ties at the cutoff share the remaining slots, so tie order cannot help a model.
- **Headline metric:** the **first-fraud-day catch rate**: of the accounts that go bad for the first time, the share caught on that first day. Budget 0.5% on AMLWorld, 0.1% on TabFormer (at 0.5% the bank-style model already catches about 91% of TabFormer cases). Accounts already known to be bad are left out of the headline.
- **Always reported next to it:** recall and precision at every budget, PR-AUC per case and per transaction, calibration (Brier score against the base rate), fit and scoring time.

## Contestants

| | Contestant | What it is | Status |
|---|---|---|---|
| A | Lazy baseline | Rank by amount, no learning. Any model must beat this | Built |
| B | Checklist + LightGBM | 34 past-only red-flag features (activity bursts, unusual amounts, new merchants or counterparties, money in versus out) into a gradient-boosted tree model: roughly what banks use | Built |
| C | TSFM only | LightGBM on the TSFM's 16-number summary of each account's history plus two surprise scores, nothing else | Built (TTM, Chronos-2) |
| D | B + TSFM | Contestant B's columns plus the TSFM columns, with B's exact model settings, so only the inputs differ | Built (TTM, Chronos-2) |

The TSFMs are [Chronos-2](https://arxiv.org/abs/2510.15821) (119.5M parameters, the model the AMLWorld paper used) and IBM's [TTM r2](https://huggingface.co/ibm-granite/granite-timeseries-ttm-r2) (0.8M parameters, a different lab and design). There is no GPU, so TTM runs on full data and Chronos-2 on the 20,000-account AMLWorld sample, where a CPU can finish (see [`docs/tsfm-notes.md`](docs/tsfm-notes.md)).

Stated before testing: if the TSFM helps, the gain should be larger on AMLWorld than on TabFormer, and results will be split by history length (fewer than 16 prior events versus 16 or more).

## Main result: both sealed tests

**On both sealed test periods, adding a time series foundation model (TTM) to the bank-style model gave no detectable gain in newly bad accounts caught on their first bad day at the pre-registered budget.** AMLWorld: 34.5% against 34.4% at 0.5%, +0.1 points (95% interval -1.6 to +1.9, Holm p 0.94), 1,798 newly bad accounts. TabFormer: 13.2% against 11.2% at 0.1%, +2.0 points (95% interval -0.6 to +5.0, Holm p 0.16), 243 newly bad cards.

Both plans were sealed by hash and committed before scoring (locks `f6ff26be` and `701e5f22`, commit `4a21200`), and each was test run number 1. Both canaries passed, and on both tests the bank-style model retrained on shuffled labels scored like random ranking (AMLWorld +0.1 points [-0.2, +0.4]; TabFormer +0.4 [-0.1, +1.4]).

| First-fraud-day catch | AMLWorld, 2022-09-08 to 2022-09-10, at 0.5% | TabFormer, 2017-04-01 to 2019-12-31, at 0.1% |
|---|---|---|
| Newly bad accounts | 1,798 | 243 |
| A. Lazy baseline | 1.6%: -32.8 [-35.0, -30.7] | 1.4%: -9.8 [-13.9, -5.7] |
| B. Checklist + LightGBM | 34.4% (reference) | 11.2% (reference) |
| C. TTM only | 1.0%: -33.4 [-35.6, -31.2] | 2.2%: -9.0 [-12.9, -5.3] |
| **D. B + TTM** | **34.5%: +0.1 [-1.6, +1.9], p 0.94** | **13.2%: +2.0 [-0.6, +5.0], p 0.16** |

Differences are against B in percentage points, with 95% account-level bootstrap intervals and Holm-corrected p-values.

Descriptive only (not pre-registered tests): on AMLWorld, D was ahead at the tightest budget (13.6% against 11.0% at 0.1%) and on transaction-level PR-AUC (0.398 against 0.321), and behind at loose budgets (58.8% against 63.1% at 2%, 77.3% against 79.5% at 5%), with no clear difference in either history group (short: 32.8% against 33.6%; long: 36.2% against 35.2%). On TabFormer, D was ahead at every budget (for example 33.9% against 29.9% at 0.5%, 77.0% against 72.4% at 5%). Also on TabFormer, B's catch at 0.5% fell from 90.1% on validation (2016) to 29.9% on the test period, consistent with a model trained on data up to October 2015 going stale over several years.

**Why AMLWorld differs from validation:** on the single validation day, D was +5.7 points ahead, but that came from the second variant tried (standardizing embeddings before PCA), chosen after the first variant made D worse. The sealed test period has 2.7 times as many newly bad accounts and was untouched by any choice. It is the number that counts, and it is why the test was sealed before scoring.

Runs: `20261116T190641Z_amlworld_test_f6ff26be_ac67fd` and `20261117T045139Z_tabformer_test_701e5f22_2e74f8`. Full tables: `uv run tells report artifacts/runs/<run>`.

## Version 2: pre-registered, fresh data, sealed

**On a fresh sealed test, adding Chronos-Bolt-tiny summaries to the bank-style model caught 3.2 points more newly bad accounts on their first bad day at the pre-registered 0.5% budget (24.0% against 20.7%, 95% interval +1.1 to +5.4, Holm p 0.016). The other variant, TTM with recent pooling, gave no detectable gain (+0.8, interval -1.2 to +2.8).** That meets the win rule written before sealing (`docs/v2-plan.md` section 6): Holm p below 0.05, interval above zero, canary and control passing.

Why v0.2 exists: both v0.1 test periods were used, so trying new models on them would be fishing. Diagnosing v0.1 (`docs/analysis/why-no-gain.md`) suggested two fixes, fixed in advance: `ttm_recent` (TTM summary of the most recent patch, 64 PCA components instead of 16) and a second pretrained model. MOMENT-1 was the first choice but measured 143 ms per account-day on CPU (about 190 CPU hours), so before any result it was replaced by a rule written first (the cheapest different-family model under 10 ms per account-day): Chronos-Bolt-tiny. The test is AMLWorld LI-Small, which no model had touched, with the same split, contestants, and headline as v0.1. The plan was sealed by hash and committed (lock `cf534a03`, commit `b8a1927`) before any LI-Small score, and the test was scored once.

| AMLWorld LI-Small, 2022-09-08 to 2022-09-10, first-fraud-day catch at 0.5% | Catch | Difference vs B [95% interval] | Holm p |
|---|---|---|---|
| Newly bad accounts | 1,549 | | |
| A. Lazy baseline | 1.2% | -19.5 [-21.5, -17.3] | 0.010 |
| B. Checklist + LightGBM | 20.7% | reference | |
| C. TTM recent only | 3.7% | -17.0 [-19.0, -14.8] | 0.010 |
| D. B + TTM recent | 21.6% | +0.8 [-1.2, +2.8] | 0.42 |
| C. Chronos-Bolt only | 2.8% | -17.9 [-20.0, -15.7] | 0.010 |
| **D. B + Chronos-Bolt** | **24.0%** | **+3.2 [+1.1, +5.4]** | **0.016** |

Canary passed; the bank-style model retrained on shuffled labels scored like random ranking (+0.0 points, -0.3 to +0.4). Holm corrects across the five comparisons; across all four "B + TSFM" sealed tests in the project, a Bonferroni bound on the raw p (0.008) is 0.032, still below 0.05.

**How to read it, with caveats:** the gain is modest (about 50 more of 1,549 newly bad accounts at the same review budget), on one synthetic dataset, and specific to Chronos-Bolt, not any TSFM. The LI-Small validation day pointed the other way (-2.1, interval -5.9 to +1.4, 580 accounts); the sealed test is three days with 1,549 accounts and is the pre-registered number. Descriptively, D was ahead at tight budgets and behind at loose ones (68.7% against 73.5% at 5%), the same pattern as v0.1 on AMLWorld, and ahead in both history groups (short 26.2% against 23.5%; long 21.6% against 17.7%). Run: `20261117T235515Z_amlworld_li_v2_test_cf534a03_0f604f`. Plan: [`docs/v2-plan.md`](docs/v2-plan.md).

## Validation results (before sealing)

These are validation results, not findings. They were produced before the test periods were scored, and one setting (standardizing embeddings before PCA) was changed after seeing the first validation run, so only the test period can confirm anything. Every number is copied from the run files named below; full tables are produced by `uv run tells report <run>`.

**Headline: share of newly bad accounts caught on their first bad day.** Differences are against contestant B, in percentage points, with 95% intervals from 1,000 account-level bootstrap resamples and Holm-corrected p-values.

| | AMLWorld, full data (main test) | AMLWorld, 20,000-account sample | TabFormer, 300-card sample |
|---|---|---|---|
| Validation period | 2022-09-06 | 2022-09-06 | 2016 |
| Budget / newly bad accounts | 0.5% / 672 | 0.5% / 23 | 0.1% / 29 |
| A. Lazy baseline | 2.1% | 4.3% | 1.3% |
| B. Checklist + LightGBM | 31.5% | 39.1% | 9.5% |
| C. TTM only | 3.0% | 4.3% | 0.0% |
| **D. B + TTM** | **37.2%: +5.7 [+2.3, +9.1], p 0.006** | 34.8%: -4.3 [-23.6, +11.8] | 8.7%: -0.8 [-2.2, 0.0], p 0.31 |
| C. Chronos-2 only | not run (needs a GPU) | 4.3% | not run |
| D. B + Chronos-2 | not run (needs a GPU) | 43.5%: +4.3 [-10.5, +18.2] | not run |

TabFormer on full data (run `20261116T193405Z_tabformer_valid_701e5f22_d9a420`, validation 2016, 556 newly bad cards, 0.1% budget): A 0.7%, B 28.4%, C 4.2%, D 31.0%; D minus B +2.5 points [-1.1, +6.0], Holm p 0.16. Its label-permutation control was not consistent with chance (see "Problems found" item 9).

What this says so far:

- On full AMLWorld, adding TTM's summary of each account's history to the bank-style model caught more new laundering accounts on their first day, mostly when review slots are scarce: at a 0.1% budget it nearly doubled (15.0% against 7.9%), while at 2% and 5% it was slightly behind (64.0% against 65.2%, 80.1% against 83.0%). The gain appears for both short-history and long-history accounts (33.8% against 28.1%, and 44.2% against 38.7%), and TTM columns account for 16.5% of D's SHAP attribution.
- TTM on its own is weak everywhere (C): it helps as a complement to the checklist, not as a replacement.
- The two samples are too small to see an effect of this size (23 and 29 newly bad accounts; intervals 20 to 30 points wide). Chronos-2 is only on the AMLWorld sample because a CPU cannot embed the full data in reasonable time (2.7 hours for 78,686 account-days, against about 1.3 minutes for TTM).
- Every run passed its canary, and every label-permutation control (the bank-style model trained on shuffled labels) scored like random ranking.

Runs: `20261115T041547Z_amlworld_valid_f6ff26be_5e9b71`, `20261115T212743Z_amlworld_small_valid_feecada6_92f7a2`, `20261115T042711Z_small_valid_0f1dcdc6_df305f`. The first TTM run on full AMLWorld (`20261115T031830Z_amlworld_valid_f6ff26be_96919d`, before standardized PCA) made D worse (-11.6 points) and stays on record as a tried variant.

## Problems found and fixed along the way

These are the moments that made the evaluation more trustworthy:

1. **A fake signal in the data.** The last eight days of AMLWorld are about 60% laundering against 0.1% before, a generator artifact. Any model would have scored well by learning "late date means laundering". Removed.
2. **A dataset that could not test the idea.** IEEE-CIS looked ideal (real, anonymized), but after rebuilding account ids the median account appears once, and 66% of later transactions on a fraud account are labeled fraud, a sign labels were copied forward. Set aside.
3. **A metric that was too easy.** On TabFormer the bank-style model caught about 96% of fraud cases at a 1% budget, leaving no room to see a gain. Added a 0.1% budget and made AMLWorld the main test.
4. **A headline that counted old news.** "First fraud day" first counted accounts already known to be bad before the period: 19% of AMLWorld and 46% of TabFormer positives. Fixed to count only new catches.
5. **A biased luck check.** The first bootstrap re-ranked each resample, so duplicated accounts competed for the same review slots and one interval did not contain its own estimate. Fixed by forming the queue once on real data; every result now reports the bootstrap mean so this bias would be visible.
6. **A blind canary.** The first canary sample on AMLWorld had no laundering accounts, so a label leak could not be detected. The sample now always includes positive accounts, and the Cleanroom refuses a sample that cannot catch it.
7. **A first TSFM result that came from two problems, not from the model.** The first TTM run made the bank-style model worse on AMLWorld. Two causes: PCA on raw embedding numbers was dominated by a few numbers on a huge scale, and AMLWorld's training days hold almost only brand-new accounts (9.3% with 16 or more earlier events) while the validation day is half established accounts (48.4%). Embeddings are now standardized before PCA, every run reports this history mix, and the first run is kept and counted.
8. **A flaky CI test.** Two runs starting in the same second shared a folder on fast CI machines. Run folders now get a unique suffix and still refuse to overwrite.
9. **A control that did not look like chance.** On TabFormer validation, the bank-style model retrained on labels shuffled within each day caught 5.9% of newly bad cards against 0.1% for random ranking (+5.8 points [+4.0, +7.8]). Shuffling within a day keeps each day's fraud rate, which a model might still learn from. The same control on the TabFormer sealed test was consistent with chance. A follow-up control that shuffles across all days is in [`docs/analysis/tabformer-shuffle-scope-control.md`](docs/analysis/tabformer-shuffle-scope-control.md). Outcome: not a leak. The excess at 0.1% fell to +1.5 and +0.9 points (two seeds), and a model trained on labels shuffled across all days has no label information, so the rest comes from the features: busier account-days get higher maximum scores even under noise, and a tree fitted to noise still flags unusual transactions, which TabFormer fraud tends to be. The lesson is that a constant score is too weak a stand-in for chance on this kind of data (methodology M42).

## Improved with an outside review by Grok

We used Grok, xAI's coding assistant, to improve this project. On 2026-12-28 it did a read-only review of the time-split code (`packages/cleanroom/src/cleanroom/split.py`). Grok did not edit any files: its findings were treated as claims, and Claude Code tested each one before writing a fix.

| Grok's claim | Outcome |
|---|---|
| The split check misses rows outside their own time window (2 claims, one a special case of the other) | Real. Fixed: `Split.check` now rejects them |
| A negative gap switches off the minimum-gap check | Real. Fixed: `Split` now refuses it. The same claim also noted that a missing gap setting is read as 0, which stays as is because every config sets it |
| End dates are left out of a window; training cannot start on the first test origin | Wrong (2 claims). Both are intended behavior |
| Rolling splits default to no gap and can overlap | True but a design choice, and Tells does not use rolling splits. Unchanged |

Tests for both fixes failed on the old code and pass on the new code. **No published result changes:** Tells places rows by date and checks them right away, and every config has a positive gap. All six configs also pass the stricter check on the prepared data. Details: [`docs/decisions.md`](docs/decisions.md).

## Limitations

The short list. The full register, with what was done about each, is in [`docs/methodology.md`](docs/methodology.md#limitations-register), and [`docs/expert-review.md`](docs/expert-review.md) lists what an expert reviewer would still ask (mainly: is the v0.2 gain caused by pretraining, and how much would training randomness widen the interval).

- Synthetic data only, from two IBM generators. Nothing here shows how a model performs at a real bank.
- AMLWorld has ten usable days, so gaps are one day and validation is a single day; intervals will be wide.
- The gaps (90 days for cards, 1 day for laundering) are assumptions about label delay.
- Contestant B has no graph features, so it is weaker than the best published AMLWorld models. It does have money-movement red flags, so it is a fair baseline, not a strawman.
- The AMLWorld copy is a mirror whose counts match the paper; the comparison with the official Kaggle checksum is still to do (one command, in [`docs/runbook.md`](docs/runbook.md)).
- This is not a production system. The agent runs experiments and drafts reports (one live run so far, rejected by its Critic); it never decides who is fraudulent.

## Quickstart

```
uv sync --all-packages --extra tsfm                # tells, cleanroom, and the TSFM packages (CPU)
uv run pytest -q                                   # all tests; data and model tests skip without them
uv run tells prepare tabformer                     # after downloading (see data/README.md)
uv run tells run configs/small.yaml                # 300-card TabFormer sample, validation year 2016
uv run tells report artifacts/runs/<run id>        # the tables, built from the run files
```

On a laptop CPU the small run took 7 to 10 minutes with the TTM embedding cache already filled (measured 2026-11-18); the first run also embeds 528,780 account-days with TTM. `bash scripts/demo.sh` shows tests, a run's report, and the sealed v0.2 headline in about two minutes. Every config with a TSFM contestant needs the `tsfm` extra; without it `tells run` stops at `import torch`. `uv run tells prepare amlworld` and `uv run tells run configs/amlworld_small.yaml` run the 20,000-account AMLWorld sample, where Chronos-2 embedding takes hours on a CPU the first time.

`uv run tells run configs/amlworld.yaml` runs the full main test on the validation period. Scoring the test period needs `uv run tells lock <config>` first.

## Where things are

| Path | What |
|---|---|
| [`docs/explain-the-project.md`](docs/explain-the-project.md) | **The project as a story: every step, why, what it caused, and how to explain it in an interview.** Read this first |
| [`docs/findings.md`](docs/findings.md) | Findings and limits: what worked, what did not, what could not be tested, next steps |
| [`docs/runbook.md`](docs/runbook.md) | The owner's manual steps, one command each: live agent run (done 2026-11-22), Kaggle checksum comparison, terminal recording |
| [`docs/v2-plan.md`](docs/v2-plan.md) | Pre-registered plan for v0.2: two variants, fresh sealed test on AMLWorld LI-Small, success rule fixed in advance |
| [`docs/methodology.md`](docs/methodology.md) | **Every choice: what, why, what else was considered, limitation.** Start here to understand the project |
| [`docs/decisions.md`](docs/decisions.md) | Dated diary of what was built and why, in plain English with analogies |
| [`docs/data-fit.md`](docs/data-fit.md) | Measured fit of every candidate dataset |
| [`docs/audits/`](docs/audits/) | Three leak audits with PASS / FAIL per check, including one proving the test was sealed before scoring |
| [`docs/analysis/amlworld-test-descriptive.md`](docs/analysis/amlworld-test-descriptive.md) | AMLWorld sealed test: intervals at every budget, per-day results, who catches whom (descriptive, generated after the sealed runs) |
| [`docs/analysis/tabformer-test-descriptive.md`](docs/analysis/tabformer-test-descriptive.md) | The same for the TabFormer sealed test (descriptive, generated after the sealed runs) |
| [`docs/analysis/tabformer-shuffle-scope-control.md`](docs/analysis/tabformer-shuffle-scope-control.md) | Follow-up label-permutation control that shuffles across all days (generated after the sealed runs) |
| [`PLAN.md`](PLAN.md) | Background from zero, requirements, the 30-day plan |
| `packages/cleanroom/` | The shared honest-exam toolkit |
| `src/tells/` | Loaders, features, contestants, harness, evaluation |
| `configs/` | Experiment configs; the split, budgets, and headline are fixed here |

## Progress

| Phase | Days | Status |
|---|---|---|
| 0. Decisions and data fit | | Done |
| 1. Repo, data loaders, time split | 1 to 3 | Done |
| 2. Scoring harness, metrics, features, bank-style model | 4 to 8 | Done |
| 3. Lock, luck checks, canary, Cleanroom v0.1 | 9 to 11 | Done |
| 4. TSFM contestants | 12 to 17 | Done (validation) |
| 5. Controls, explainability, cost | 18 to 20 | Done |
| 6. Agent harness | 21 to 25 | Done; one live run (2026-11-22), Critic rejected the draft (`docs/agent-live-run/`) |
| 7. Seal, test, findings, write-up | 26 to 30 | Both sealed tests done; findings written |
| v0.2. Pre-registered follow-up on fresh data | | Done: sealed LI-Small test scored once; Chronos-Bolt variant +3.2 points (Holm p 0.016), TTM recent no gain |

## License

MIT, see [LICENSE](LICENSE). It covers the code and documents in this repo. Datasets are not included and keep their own terms.
