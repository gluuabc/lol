# DraftAtlas

DraftAtlas builds a reproducible, single-game draft analytics foundation for Category 2 of the Cloud9 × JetBrains Sky's The Limit 2026 hackathon. It covers historical picks, player comfort proxies, champion combinations, opposition, and factual lineup composition. Game 1 offers a view without earlier series selections. A later phase can use these tables in a single-game evaluator and a multi-game Fearless organizer. [Competition brief](https://cloud9.devpost.com/details/submission-specifics)

## Project and environment

Open this repository in PyCharm Pro. Set the project interpreter to the local `.venv` and select the same interpreter for Jupyter notebooks and pytest run configurations. Use the repository root as the working directory. Set `STL_DATA_DIR` and `STL_OUTPUT_DIR` in real-data run and debug configurations. Right-click a test to run or debug it, or configure pytest with the markers below. Python 3.13 is supported by the package constraints. This project was exercised with the IDE-configured Python 3.14 environment.

JetBrains Air's PyCharm integration created the virtual environment, reported its exact interpreter and package manager, and created, edited, and inspected all six source notebooks through its notebook model. Batch Python and pytest ran with that interpreter. The notebook CLI used nbclient to execute each source in a local kernel and write an ignored executed copy.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.lock.txt
python -m pip install -e .
```

On Windows PowerShell use `.\.venv\Scripts\Activate.ps1`. The lock records the versions installed for validation. Packages with platform-specific requirements may need the platform equivalents recorded by pip.

## Authorized data

During the contest and judging, obtain the official GRID starter as a sibling clone if authorized. Read its README, AGENTS.md, and proprietary license. Keep raw sources outside this project and leave the source untouched. Use local, team-only access under the contest terms. Keep GRID inputs, all derivatives, charts, caches, executed notebooks, and credentials out of Git and public artifacts. [Official GRID starter and license](https://github.com/cloud9esports/stl-hackathon-2026-grid-starter)

```bash
git clone https://github.com/cloud9esports/stl-hackathon-2026-grid-starter.git ../stl-hackathon-2026-grid-starter
export STL_DATA_DIR="../stl-hackathon-2026-grid-starter"
export STL_OUTPUT_DIR="./data"
git check-ignore data/processed/player_game.parquet data/executed_notebooks/01_data_audit.ipynb .env
git diff --cached --name-only
```

PowerShell uses `$env:STL_DATA_DIR = "../stl-hackathon-2026-grid-starter"` and `$env:STL_OUTPUT_DIR = "./data"`. An in-project output root must be ignored. Paths outside the project are also supported. The source-code licensing decision is pending.

## Run and verify

```bash
python -m draftatlas.cli audit
python -m draftatlas.cli clean
python -m draftatlas.cli roles
python -m draftatlas.cli enrich
python -m draftatlas.cli analyze
python -m draftatlas.cli events-smoke
python -m draftatlas.cli notebooks
python -m draftatlas.cli validate
python -m pytest -q -m "not real_data" --junitxml=data/reports/pytest_unit.xml
python -m pytest -q -m real_data --junitxml=data/reports/pytest_real.xml
python -m draftatlas.cli run-all
```

`run-all` executes the stages in dependency order and updates validation from available JUnit logs. Run both test suites after source or artifact changes and run `validate` again to incorporate current evidence. `--offline` only uses already validated, local Riot cache entries. `--synthetic` selects the handmade fixture and writes to `data/synthetic`. Its small sample and unavailable external evidence can leave gates unresolved. The real suite requires the clone and generated artifacts. PASS denotes verified execution. PARTIAL denotes available results with incomplete coverage. BLOCKED denotes an unavailable requirement. FAIL denotes a failed integrity or execution check. The CLI returns nonzero for unresolved required gates.

For role acquisition, the pipeline supports local public, dated Oracle's Elixir CSV exports and LEGGENDS split roster HTML, plus reviewed evidence. See [the role evidence guide](docs/ROLE_EVIDENCE_GUIDE.md) for cache names, provenance, and review rules. Riot champion mappings use exact numeric major.minor and the highest available build for that patch. A reviewed exact-patch alias can be supplied via `config/champion_aliases.csv` or ignored `data/external/champion_aliases.csv`. Human-reviewed tactical traits use `config/champion_features.template.csv` and ignored `data/external/champion_features.csv`. Unknown annotations are represented as null.

## Data and outputs

```text
src/draftatlas/     CLI, data contracts, enrichment, matrices, events, reports
config/             thresholds and review templates
notebooks/          six cleared source notebooks
docs/               dictionary, methods, evidence guide, test plan
tests/              handwritten fixtures and local integration suites
data/               ignored external, processed, matrices, reports,
                    executed_notebooks, and manifests folders
```

Game grain is title, series, session and game. Player-game adds team and player. Team-game adds team and has a validated five-champion lineup. The standard views are ALL, GAME1, RECENT_2026 and RECENT_2026_GAME1. Player summaries and champion patch matrices retain patches as strings. The player-game role fields track dated roster assignments. Riot class tags describe champion archetypes.

| Matrix | Historical question | Parquet basename |
|---|---|---|
| M1 | What did a player pick, and how concentrated was the pool? | player_champion_matrix, player_pool_summary |
| M2 | How did champion use vary by patch, side, and verified position? | champion_summary, champion_patch_matrix, champion_side_matrix, champion_role_matrix |
| M3 | Which allied pairs recur and how does their lift compare? | champion_synergy_matrix |
| M4 | Which three-champion allied cores recur? | champion_triple_matrix |
| M5 | Which champions faced each other across teams? | opposed_champion_matrix |
| M6 | What outcomes accompany opponents in the same verified position? | lane_counter_matrix |
| M7 | What outcomes accompany opposition across verified positions? | cross_role_counter_matrix |
| M8 | Which Riot classes and reviewed traits occur in lineups? | champion_features, team_composition_features, composition_summary, feature_coverage |

For N eligible observations and W wins, the raw win rate is W/N and the displayed Bayesian smoothing is (W+2)/(N+4). Wilson intervals use 95% nominal coverage. Pick share uses that player's eligible games. Pair lift is observed co-picks divided by the count expected from independent marginals. Residuals compare the same out-of-time sample against the fixed additive baseline. N=0 yields null metrics, and low counts remain available. Displays default to N≥10, with explicit exceptions for counts, exploratory panels, and N≥5 triples. These are descriptive associations. [Methodology](docs/METHODOLOGY.md)

For an on-demand view, call `draftatlas.analysis.on_demand(Paths.load(), FilterSpec(...), manifest_id)` with the local input manifest ID. `FilterSpec` accepts exact patch strings, side, game number, team, player, verified position and UTC date bounds. Player and position filters return player-grain statistics. Team and side filters preserve the complete opposing lineup for directional matchup calculations.

The actual run is recorded in `data/reports/FINAL_VALIDATION.md` and `data/reports/validation.json`. Use `data/manifests/run_manifest.json` to identify sources, configuration and stage provenance. Notebook figures are in `data/reports/` and executed copies are under `data/executed_notebooks/`. The two event feeds are a bounded draft reconciliation exercise. Full draft-action ingestion, early-game time series, expert tactical feature review, a single-game evaluator and multi-game optimization are future work.


## Local AI Coach

With authorized local data and the existing virtual environment, install `fastapi uvicorn httpx` and run `python -m draftatlas.board_api`. Candidate is the default single-game profile; Prediction, Strategy and the original BO5 planner are selectable. See [coach delivery and validation](docs/COACH_DELIVERY.md) for the full HTTP replay, independent evaluation protocol and draft PR checklist. Keep all real-data outputs local.
