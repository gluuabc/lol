# DraftAtlas — Final technical report

## Scope
Single-game draft decision support for the hackathon. Predict historical behavior separately from strategic recommendations. Preserve the existing Fearless and BO5 planner; no BO5 strategy redesign.

## Architecture and development
- P0: chronological boundaries, conservative roster-only training, and series integrity checks. Six hours is a completion proxy, not an observed end timestamp; a complete leakage audit is not claimed.
- P1: independent ban behavior model, ordered historical pick examples, legal candidate pools and paired replay.
- P2: rolling eligible ban history, phase-specific pick models, opponent demand proxy and simulated lineup win ranking.
- P3: ablations for phase, denial, win and frozen history; synthetic counter, flex and order checks.
- P4: freeze candidate profile and compare paired decisions with series-cluster bootstrap.
- P5: local FastAPI /api/coach, mode selection, two-match in-memory cache, HTTP contract tests and opening-ban benchmark.
- P6: guard missing splash art, explain initial preparation, expose additive score components and provide a full-draft HTTP smoke-test command.

## Frozen model profiles
Candidate uses phased behavior ranking for picks and unified strategic ranking for bans. Prediction uses phased behavior ranking. Strategy uses phased strategic ranking. Legacy /api/plan remains separate. Strategic score is behavior + 0.15 * opponent demand proxy + 2 * (simulated win - 0.5). Shortlisting and rollout remain approximations; unseen public picks may use the legacy fallback. Prediction scores are not calibrated probabilities. The additive explanations are not causal champion matchup effects.

## Evaluation protocol
Use chronological training, actual observed prefixes, dynamic legal pools and paired decision identifiers. Compare Top-1/3/5 against P1 and use paired series-cluster bootstrap for Top-5 differences. Development-window comparisons are exploratory and unadjusted for multiple comparisons. The selected candidate was chosen on inspected data; then checked once on an untouched holdout window (see Independent holdout validation). The service refits per match, unlike the frozen-window audit, so audit accuracy is not a verified service accuracy claim. Historical behavior hits do not establish improved match wins.

## Independent holdout validation
The protocol was frozen before the holdout run: candidate profile, weights, features and evaluation code were fixed, and nothing that affects scoring changed after holdout output was seen (a short timing run beforehand only checked that decision records were well formed). The held-out window is series starting from 2025-07-15 up to but not including 2025-09-29. No development audit used it; they all scored the latest 50 series. The one known exception is that the win model's regularisation strength may have been chosen on time folds that cover this window. Behavior models are trained only on series that ended 6 hours before the first held-out series, the pipeline's existing embargo rule; within the window, each series' history adds earlier held-out series under the same 6-hour rule, as in the P4 audit. Held-out series with invalid event feeds are skipped and counted, not scored.

The popularity baseline ranks candidates from the same pre-series history the model uses: patch then overall pick counts for picks, ban counts for bans. P1 is the previous model run exactly as in the P4 audit; its ban features use history frozen at the start of the window, so it sees no more than the model. For picks we also report a player-pool baseline (historical champion counts of the acting team's players who do not yet hold a champion in the real prefix). We report pick and ban Top-1/3/5 with denominators of all decisions, and paired series-cluster bootstrap 95% intervals for Top-5 differences. One comparison was pre-specified, candidate overall Top-5 versus popularity; all others are exploratory. Win-probability calibration scores the final lineups of every held-out game, from the blue side, against the training-period blue win rate: Brier skill score, AUC and ECE over equal-count bins, with series bootstrap intervals. The same code was run on the dev window (`--dev-window`, latest 50 series) so both use one method.

Results. On holdout the candidate beats popularity for picks and bans, with intervals excluding zero. Its margin over popularity is no smaller on holdout than on dev, so the dev comparison does not look inflated by model selection. Gains over P1 appear only for bans, on both windows. Win probabilities are modestly better than the base rate. The mean prediction sits slightly above the observed blue win rate, but no reliability bin's interval excludes perfect calibration.

Limitations. There is only one window, and it appears easier than dev: the popularity baseline also scores higher on it. It is earlier than dev, so this is not a prospective test. Each step is predicted from the real draft prefix. Six hours is a completion proxy. Matching historical choices does not show more wins. The service refits per match, so this describes the frozen audit, not live accuracy.

Code: `src/draftatlas/holdout_eval.py`, `src/draftatlas/holdout_calibration.py`, `tests/test_holdout_split.py`. Outputs stay local and git-ignored in `$STL_OUTPUT_DIR/reports/holdout/` and `reports/holdout_dev/`. Run:
```bash
python -m pytest tests/test_holdout_split.py -q
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m draftatlas.holdout_eval --test-start 2025-07-15 --test-end 2025-09-29 --train 80 --samples 8
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m draftatlas.holdout_eval --dev-window --latest 50 --train 80 --samples 8
python -m draftatlas.holdout_calibration --test-start 2025-07-15 --test-end 2025-09-29
```

## Verification status
P5 automated tests and manual board checks were reported successful by the local operator. Opening-ban warm/cold service benchmarks were run locally; they do not measure browser latency or the full draft. P6 changes and full-draft HTTP smoke test have not been rerun by the author. Independent prospective evaluation and browser automation remain unverified. The missing-resource guard is a proposed fix, not a confirmed resolution.

## Reproduction
Use the authorized local environment described in README. Run:
```bash
python -m pytest tests/ -q -rs
python -m draftatlas.p4_audit
python -m draftatlas.p5_benchmark
python -m draftatlas.p6_verify
python -m draftatlas.board_api
```
For prospective evaluation, record a cutoff beyond every inspected series before examining new outcomes, then use the protocol in [COACH_DELIVERY.md](COACH_DELIVERY.md). Do not label the default replay independent.

## Data governance and handoff
This public report intentionally excludes licensed data, derived numerical results, screenshots and caches. Authorized reviewers should inspect local reports under the applicable license. No credentials or real-data artifacts should be committed. Freeze ranking weights, retain the legacy planner, and review the outstanding validation limitations before merge.
