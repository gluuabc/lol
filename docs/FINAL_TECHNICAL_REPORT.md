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
Use chronological training, actual observed prefixes, dynamic legal pools and paired decision identifiers. Compare Top-1/3/5 against P1 and use paired series-cluster bootstrap for Top-5 differences. Development-window comparisons are exploratory and unadjusted for multiple comparisons. The selected candidate was chosen on inspected data; independent validation remains outstanding. The service refits per match, unlike the frozen-window audit, so audit accuracy is not a verified service accuracy claim. Historical behavior hits do not establish improved match wins.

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
