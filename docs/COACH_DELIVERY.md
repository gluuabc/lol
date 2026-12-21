# Coach delivery and validation

The candidate profile uses phased behavior ranking for picks and unified strategic ranking for bans. Prediction and Strategy remain selectable. Legacy BO5 planning remains separate. Ranking weights are frozen; the HTTP service refits per match rather than using the frozen evaluation-window coefficients.

## Local verification

Activate the existing environment and configure authorized local data as described in README.

```bash
python -m pytest tests/ -q -rs
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m draftatlas.p6_verify
python -m draftatlas.board_api
```

The HTTP smoke test exercises all twenty actions for each coach mode using recommended legal actions. It is not a browser test or an accuracy replay. Inspect the browser network panel for invalid resource URLs and verify mode switching, undo, and missing win estimates.

Score components are additive behavior, denial and simulated-win contributions. These are model explanations, not causal champion matchup effects. Missing components indicate fallback.

## Independent validation

Before inspecting new outcomes, record the latest previously inspected series timestamp, code revision, authorized dataset version, and fixed evaluation settings locally. Obtain authorized unseen series after that boundary. Run:

```bash
python -m draftatlas.p4_audit --test-after "$UNSEEN_CUTOFF" --latest 50 --train 80 --samples 8
```

Do not use an arbitrary cutoff within previously inspected data. If insufficient unseen series exist, report validation as blocked. This evaluates the frozen audit protocol, not the per-match HTTP refit. Keep reports and all licensed derivatives local. Series-cluster bootstrap intervals are exploratory unless a primary comparison is specified in advance.

## Draft PR text

Title: Integrate audited single-game draft coach and local validation

Summary: chronological training safeguards, ordered draft features, legal candidate filtering, prediction and strategy profiles, local HTTP integration, caching, score explanations and validation tooling. No BO5 strategy redesign.

Review checklist: confirm local tests, HTTP replay, browser checks, independent evaluation status, and data-license compliance. Do not attach reports, metrics derived from licensed data, caches, screenshots containing licensed data, or credentials. Do not merge until team review.
