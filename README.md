# Fourth & Risk

Watching football, I’m often more curious about the decision to go for it than the result of the play. Does a team still look unusually aggressive once we account for the situations it faces?

**19,170 decisions across five seasons.** Teams went for it on 30.4% of fourth downs while trailing and 13.2% while ahead. The interactive dashboard lets you compare teams with a common forecast, inspect calibration and try your own game situation. It predicts what teams tend to do. A win-maximizing recommendation would require a different study.

![Fourth & Risk showing 2025 league-wide rates by field position and distance](docs/dashboard.png)

[View the scenario tool](docs/scenario.png) · [Evaluation results](results/metrics.csv) · [Team estimates](results/test.csv)

## Run locally

Use Python 3.12 in the repository root. The first run needs internet access to GitHub and about 106 MiB for five source files. No API key is required.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pytest -q
python pipeline.py
python -m streamlit run app.py --server.address 127.0.0.1
```

On Windows activate with `.venv\Scripts\Activate.ps1`. Open the printed local URL. For a clean data refresh move the ignored data directory aside and rerun the pipeline. If a download fails, check GitHub connectivity or place each official Parquet file at `data/2021.parquet` through `data/2025.parquet`. A missing column, wrong season or repeated game/play key stops processing. Compare [source hashes and missing counts](results/source.json) before comparing runs because upstream revisions can change results.

## From play records to estimates

1. **Ingest.** Python requests downloads the [nflverse play-by-play releases](https://github.com/nflverse/nflverse-data/releases/tag/pbp) directly for explicit file control. pandas and PyArrow read only required fields using [nflverse definitions](https://nflreadr.nflverse.com/articles/dictionary_pbp.html). Credit to nflverse and nflfastR contributors under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). This analysis filters and aggregates their data. Raw files stay local.
2. **Curate.** DuckDB [SQL](sql/decisions.sql) assigns one exclusion per row in priority order. Of 247,284 events across regular seasons and playoffs, 225,671 were outside fourth down, 145 outside regulation, 2,283 flagged for penalties, timeouts or unknown flags, 15 ambiguous or clock plays, and zero further records failed context checks. See the [nonempty audit stages](results/audit.csv). A run or pass counts as going, including sacks coded as passes. Punts and field goal attempts count as kicking regardless of outcome. Nullified no-play records are excluded. Fakes and broken plays can misrepresent intent.
3. **Summarize.** [Team SQL](sql/summary.sql) joins league rates to team seasons and computes changes with LAG. [Context SQL](sql/context.sql) uses grouping sets for separate and joint summaries. Blank grouping columns in [context.csv](results/context.csv) indicate totals. Zones give the lower ten-yard boundary measured from the opponent’s goal.
4. **Predict.** Only pre-play yards to goal, yards needed, regulation seconds left and possession-team score margin enter scikit-learn. Team identity is withheld to make a common benchmark. Compare training prevalence, standardized logistic regression ([coefficients](results/coefficients.csv)) and histogram gradient boosting (100 rounds, at most 15 leaves, seed 11). Trees capture nonlinear interactions like short yardage near midfield. No test tuning or retraining on validation data.
5. **Display.** Streamlit and Plotly read local decisions and aggregate CSVs. The scenario tool refits the same training model locally. Season and team controls narrow the map and comparisons. Evaluation and scenarios are league-wide.

## Results on historical data

The 2021–23 training sample contained 11,619 decisions with 20.24% attempts. Validation used 3,785 decisions in 2024 (21.14%). The 2025 test set contained 3,766 (23.84%). Always predicting a kick would achieve 76.16% test accuracy while missing every attempt.

| Period | Model | ROC-AUC | Average precision | Brier ↓ | Mean forecast |
|---|---|---:|---:|---:|---:|
| 2024 | Frequency | .500 | .211 | .1668 | 20.24% |
| 2024 | Logistic | .869 | .668 | .1106 | 20.31% |
| 2024 | Boosted | .949 | .855 | .0677 | 20.18% |
| 2025 | Frequency | .500 | .238 | .1829 | 20.24% |
| 2025 | Logistic | .872 | .692 | .1188 | 21.29% |
| 2025 | Boosted | .959 | .881 | .0682 | 21.56% |

Boosting ranked situations well but underestimated 2025 attempts by 2.28 percentage points. [Calibration bins](results/calibration.csv) group predictions in ten equal-width intervals, showing only occupied bins. In a product forecast this kind of drift could affect staffing or demand estimates even with strong ranking.

Chicago exceeded its model expectation by 5.63 percentage points in [2024](results/validation.csv) and 9.21 in [2025](results/test.csv) (138 decisions in 19 games, 95% interval +3.23 to +15.57 points in 2025). This is an exploratory comparison selected after inspecting the results. League-wide underprediction explains some of the gap. Intervals resample whole games within each team-season 2,000 times, holding the model fixed. Require 30 decisions and 10 games. Intervals omit model uncertainty and multiple-testing corrections.

Distance alone matters enormously (69.8% for one yard versus 7.7% for seven or more). The raw score association mixes field position, clock and selection effects. Opponent strength, weather, kicker range and coaching changes are missing. Removing penalties can also select an unusual subset. A useful next step would compare against a time-updated baseline and test sensitivity to those exclusions. These observations cannot establish risk preferences or causal effects.

## Verification

17 offline pytest cases passed locally on Python 3.12.3, covering identifiers, exclusions, labels, aggregates, feature boundaries, season splits, deterministic probabilities and game resampling. The workflow runs those fixtures without historical downloads. Reproduce historical metrics separately with `python pipeline.py`. All four dashboard tabs were opened in a local Chrome smoke test. No hosted deployment is required.
