# Agent report (draft for human review)

**Question:** On the TabFormer sample, does adding TTM help the bank-style model at the headline budget?

**Critic:** CHECKS FAILED, do not use.

## Narrative (written by the model; numbers are not allowed here)

**No: on the TabFormer validation period, adding TTM to the bank-style model did not clearly help at the headline budget.**

I couldn't find an existing TabFormer run to load, so I ran the `tabformer` config on the validation period. The run is `20261122T025016Z_tabformer_valid_701e5f22_8b098a`. The headline metric is first_day_recall at the headline budget, and each model is compared against B_checklist_lgbm (the bank-style model alone).

**What the run shows**
- **Bank-style model plus TTM (D_checklist_tsfm_ttm) vs. the bank-style model alone (B_checklist_lgbm):** D's headline is a bit higher than B's in the raw numbers. However, the confidence interval for the difference (`ci_low` to `ci_high`) includes zero, and the p-value (`p_value`, `p_holm`) is not significant. I'm calling this **no clear difference**. Precision and recall at the headline budget are also close for D and B, and so are `case_pr_auc` and `transaction_pr_auc`. TTM features make up only a small part of D's model (`tsfm_share_of_attribution`), and its top features are almost all the same ones B uses.
- **TTM features alone (C_tsfm_only_ttm):** clearly **worse** than B. The interval for the difference is entirely below zero and the Holm-adjusted p-value is significant. On their own, TTM features don't come close to the bank-style features.
- **Amount-only baseline (A_lazy_amount):** clearly **worse** than B, as expected.

**What needs caution**
- **The shuffled-label check failed, and this matters most.** A copy of the reference model trained on labels shuffled within each training day should score about the same as random review. Instead it scored above random: `permuted_headline` is above `random_headline`, the interval excludes zero, and `consistent_with_chance` is false. This means something other than the real labels (perhaps day-level patterns or feature artefacts) is helping all the models. Until that's explained, I'd treat all the headline levels as possibly inflated. The leak checks did pass (`canary.ok`), so it isn't an obvious look-ahead leak.
- **Short-history accounts can't be judged.** D and C look better than B for accounts with short histories, but there are very few such cases (`by_history.short_history.n_first_positive_cases`), so that's noise, not evidence.
- **Other budgets weren't formally tested.** The run only reports confidence intervals at the headline budget. The `by_budget` values elsewhere show D and B close together, but that is untested.

**What I didn't test**
- The sealed test period. Everything here is validation only.
- Other foundation models besides TTM, or other TTM settings (context length, PCA size).
- Repeat runs with different random seeds.
- Why the shuffled-label check failed.

## Numbers (inserted by code from the result files)

# Run `20261122T025016Z_tabformer_valid_701e5f22_8b098a`

Config `tabformer`, part `valid`, commit `8b704ee`, config hash `701e5f22fc77`. Canary: passed.

Headline: first_day_recall at a 0.1% daily budget. Differences are contestant minus B_checklist_lgbm, in percentage points, with a 95% account-bootstrap interval and Holm-corrected p-value.

| Contestant | Headline | Difference vs reference | 95% interval | p (Holm) |
|---|---|---|---|---|
| A_lazy_amount | 0.7% | -27.8 | [-31.5, -24.2] | 0.006 |
| B_checklist_lgbm | 28.4% | reference | | |
| C_tsfm_only_ttm | 4.2% | -24.3 | [-28.1, -20.4] | 0.006 |
| D_checklist_tsfm_ttm | 31.0% | +2.5 | [-1.1, +6.0] | 0.156 |

first_day_recall at every budget:

| Contestant | 0.1% | 0.5% | 1.0% | 2.0% | 5.0% |
|---|---|---|---|---|---|
| A_lazy_amount | 0.7% | 4.7% | 11.6% | 27.7% | 51.5% |
| B_checklist_lgbm | 28.4% | 90.1% | 96.0% | 98.4% | 99.1% |
| C_tsfm_only_ttm | 4.2% | 11.8% | 19.1% | 34.9% | 48.0% |
| D_checklist_tsfm_ttm | 31.0% | 90.9% | 95.9% | 98.6% | 99.5% |

| Contestant | Fit (s) | Score (s) | Score ms per 1,000 transactions | TSFM share of attribution |
|---|---|---|---|---|
| A_lazy_amount | 0 | 0 | 0.0 | n/a |
| B_checklist_lgbm | 584 | 31 | 18.3 | 0.0% |
| C_tsfm_only_ttm | 362 | 19 | 11.0 | 100.0% |
| D_checklist_tsfm_ttm | 689 | 28 | 16.1 | 6.6% |

TSFM `ttm` (ibm-granite/granite-timeseries-ttm-r2@ctx512@granite-tsfm-0.3.12): 10,685,057 account-days, 950 s including cache reads (0.09 ms per account-day this run; cached chunks cost almost nothing), PCA 16 components keep 85.2% of the variance.

Label-permutation control (reference model trained on shuffled labels): headline 5.9% against 0.1% for random ranking, difference +5.8 points [+4.0, +7.8]: NOT consistent with chance.


## Critic checks

| Check | Result | Detail |
|---|---|---|
| no typed numbers | FAIL | 3 numbers outside identifiers (words: zero) |
| structured summary present | pass |  |
| canary passed: 20261122T025016Z_tabformer_valid_701e5f22_8b098a | pass |  |
| label-permutation control consistent with chance: 20261122T025016Z_tabformer_valid_701e5f22_8b098a | FAIL |  |
| claim direction: D_checklist_tsfm_ttm in 20261122T025016Z_tabformer_valid_701e5f22_8b098a | pass | claimed 'no clear difference', interval and Holm p-value say 'no clear difference' |
| claim direction: C_tsfm_only_ttm in 20261122T025016Z_tabformer_valid_701e5f22_8b098a | pass | claimed 'worse', interval and Holm p-value say 'worse' |
| claim direction: A_lazy_amount in 20261122T025016Z_tabformer_valid_701e5f22_8b098a | pass | claimed 'worse', interval and Holm p-value say 'worse' |

## Tool calls

- `load_results` {'run_id': 'tabformer'}
- `run_experiment` {'config': 'tabformer', 'part': 'valid'}
- denied `load_results`: run_id 'tabformer' is not a valid run id
