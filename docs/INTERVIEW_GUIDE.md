# Fourth & Risk | Interview guide

## Start with a football question

Fourth down is usually the last chance to keep possession. A team can try to gain enough yards to earn another set of downs, punt for field position, or attempt a field goal. Even a bold-looking choice may be routine if the team is behind with seconds left. How often does a team go for it relative to what other teams tend to do in similar circumstances?

**A 30-second answer to practice**

> I studied 19,170 fourth-down decisions across five NFL seasons. I used DuckDB to separate real decisions from timeouts and other events, then trained three models on the first three seasons. I tested whether four pieces of game context could explain later choices. The boosted model ranked situations well in 2025, but it predicted a 21.56% go rate when the actual rate was 23.84%. That gap is why my dashboard shows calibration alongside team comparisons.

Keep three questions separate. This work forecasts **whether a team tries**. Conversion success asks whether it gets enough yards. An optimal decision asks which choice would yield the greatest expected value, including what might have happened under the alternatives. A failed conversion can still have been a sensible decision.

## Follow one record

Consider a hypothetical fourth-and-two, 43 yards from the opponent’s end zone, with five minutes left and the offense trailing by four. Say the team runs for one yard.

1. The source gives us a game ID and play ID. Together they identify the row. The pipeline checks uniqueness before calculating rates so duplicated plays cannot quietly overweight one game.
2. Assuming regulation time, no penalty or timeout and valid context, the SQL records a run as **go = 1**. The failed conversion still counts as an attempt.
3. The map displays the play in the 2–3 yard row and 40–49 yard column. Its score group is Behind. The predictive features keep their numeric values, in order **43, 2, 300, −4**.
4. The model receives those four numbers. The run and one-yard result stay outside the inputs. For those default scenario values, the local dashboard showed 89.0% probability of trying.
5. A go contributes approximately 1 − 0.89 = +0.11 to the sum of observed minus expected choices. A punt would contribute −0.89. Average these differences within a team-season to measure its gap.

The model pools teams, including each team’s own earlier history. The benchmark therefore represents typical league behavior for that context, including any persistent biases in the training seasons.

## Architecture and design choices

| Component | Role and tradeoff |
|---|---|
| [Python ingestion](../pipeline.py) | Requests fetches five public nflverse Parquet files directly. Explicit filenames keep the source easy to audit. A wrapper like nflreadpy could simplify season discovery. |
| pandas and PyArrow | Parquet stores columns together, so the reader can select just the required columns after downloading each full file. pandas holds the selected records in memory and connects SQL to scikit-learn. |
| DuckDB | An embedded analytical database runs SQL over a registered DataFrame. Large scans, groupings and joins are central here. A transactional server such as PostgreSQL becomes more attractive for concurrent users making small updates. |
| scikit-learn and NumPy | Standardized train and predict interfaces allow the same evaluation loop across models. NumPy also indexes bootstrap samples without copying entire play histories for every draw. |
| [Streamlit and Plotly](../app.py) | One Python application supports filters, hover counts and scenario controls. It reads local Parquet and CSV outputs, then caches the fitted scenario model. A separate service could serve predictions to many clients but would add deployment work. |

The pipeline writes aggregate evidence to [results](../results) and keeps play-level files under ignored data/. Running the dashboard does not trigger a fresh download. The scenario model is refit from the same training rows, so there is no need to load an untrusted serialized model. Run the pipeline from the repository root before launching the app. Avoid updating files while someone is using the dashboard because a partial refresh could mix two vintages.

### How the SQL protects the denominator

The denominator is the number of eligible choices. A punt is a negative example. A timeout on fourth down is an event that may precede the actual choice and gets excluded.

[decisions.sql](../sql/decisions.sql) uses an ordered CASE expression. Only the first matching exclusion counts, so [the audit](../results/audit.csv) reconciles to 247,284 raw events. Subtract 225,671 other downs or events, 145 outside regulation, 2,283 penalties, timeouts or unknown flags and 15 ambiguous or clock plays. No further rows failed the context checks. This leaves 19,170 regulation choices across regular and postseason games.

SQL has a third logical value, unknown. A missing penalty flag makes `penalty <> 0` unknown. Using `penalty IS DISTINCT FROM 0` catches both missing and nonzero flags. This conservative choice might disproportionately drop attempted conversions if those plays draw more penalties. Fakes and broken plays can also obscure what the coach intended.

[summary.sql](../sql/summary.sql) uses two common table expressions, temporary named query results. One groups by season and team, the other by season. Joining on season adds one league rate per team-season. Averaging the zero-or-one label weights each play equally. An unweighted mean of team rates would give a team with 80 choices the same influence as one with 160. The LAG window function retrieves the previous observed season within each team. If a season is missing, the previous observation may be more than a year old.

[context.sql](../sql/context.sql) uses GROUPING SETS to produce multiple summaries in one query. Empty grouping columns represent totals. Adding all counts across the file would count each decision five times. Filter to one grouping first.

## From intuition to model mechanics

**Baseline.** Every row receives the 2021–23 training go rate, 20.24%. This is a useful reference for a probability forecast. A fixed probability cannot distinguish a desperate last drive from a routine punt situation.

**Logistic regression.** First convert each feature to standard deviations from its training mean. The model adds an intercept and weighted features to obtain a score z. The sigmoid function p = 1 / (1 + exp(−z)) maps the score into a probability. Fitting penalized logistic regression rewards probabilities close to the observed labels while restraining large weights.

The [standardized coefficient](../results/coefficients.csv) for yards needed is −1.460. Holding other features fixed, a one-standard-deviation increase multiplies the estimated odds by exp(−1.460), about 0.23. Odds are p / (1 − p). This is neither a per-yard estimate nor a 77 percentage point probability decline. The straight-line assumption applies to log odds. Field position may have a more complicated pattern because field goal range creates an alternative to going.

**Histogram gradient boosting.** Imagine repeatedly asking questions such as whether the team needs two yards or fewer, then whether time is running out. Each decision tree can learn different rules within different branches. Boosting adds trees sequentially. Each new tree uses derivatives of the loss to adjust earlier scores, and a learning rate limits each adjustment. Histograms bucket feature values so split searches can aggregate observations efficiently. This project uses 100 iterations, up to 15 leaves per tree, no early stopping and seed 11. Those choices bound complexity. No claim is made that these hyperparameters are optimal.

**Cost.** Let N be raw rows, n retained rows, d features, T trees and h maximum tree depth. Scanning selected columns and expected hash aggregation scale linearly with N for a fixed schema. Ordering the retained rows can cost O(n log n). Logistic scoring costs O(d) per decision. Tree scoring traverses at most O(T h) nodes per decision. Histogram training repeatedly partitions rows and inspects binned features. A rough work estimate per tree is O(n d h + L d B) for L leaves and B bins, excluding initial binning. Actual costs depend on histogram reuse and parallelism. For G games in a team-season and R bootstrap draws, the vectorized resampling step uses O(R G) time and memory. If the league or sample grew, process draws in batches and push more selection into DuckDB.

## How to defend the evaluation

A random train/test split could expose the model to future strategic norms while it is predicting earlier seasons. The [chronological split](../results/splits.csv) trains on 11,619 choices in 2021–23, checks 3,785 choices in 2024, then evaluates 3,766 in 2025. The same three fitted models score both later seasons. The scaler learns only from training rows. Play type defines the target. Yards gained, success and post-play probabilities would leak the future. Team identity is available in advance but deliberately excluded to support team comparisons.

| Historical sample | Model | ROC-AUC | Average precision | Brier |
|---|---|---:|---:|---:|
| 2024 validation | Frequency | .500 | .211 | .1668 |
| 2024 validation | Logistic | .869 | .668 | .1106 |
| 2024 validation | Boosted | .949 | .855 | .0677 |
| 2025 test | Frequency | .500 | .238 | .1829 |
| 2025 test | Logistic | .872 | .692 | .1188 |
| 2025 test | Boosted | .959 | .881 | .0682 |

- **Accuracy** asks how often a hard label is correct. Always predicting a kick would be correct 76.16% of the time in 2025 and catch zero attempts.
- **ROC-AUC** compares a randomly selected go with a randomly selected kick. A value of .959 means the go receives the higher score about 95.9% of the time, counting ties as half. This is a ranking statistic.
- **Average precision** summarizes precision as recall increases. Precision is the fraction of flagged plays that really were attempts. Recall is the fraction of all attempts found. Average precision weights each precision by the increase in recall at that threshold. Compare .881 with the .238 prevalence baseline.
- **Brier score** averages (p − y)². Predicting .8 incurs .04 for a go and .64 for a kick. Lower is better. The score responds to both calibration and the ability to separate different situations.
- **Calibration** asks whether 40% predictions come true roughly four times in ten. The [2025 boosted 40–50% bin](../results/calibration.csv) contains 90 decisions, averaging 44.59% predicted and 58.89% observed. In contrast, 2,419 decisions below 10% averaged 2.09% predicted and 1.90% observed. A league average can hide local errors.

Reproduce these observations with `python pipeline.py` and inspect [metrics.csv](../results/metrics.csv). The clean replay reproduced the aggregate files byte-for-byte with the same input versions. Upstream corrections may change results. Check [source.json](../results/source.json) for SHA-256 fingerprints, per-season counts, duplicates and missing fields. The model scores describe historical execution. No production traffic or inference latency was measured.

## Uncertainty and behavioral interpretation

Chicago’s 2025 go rate of 28.99% exceeded its expected 19.78% by 9.21 percentage points across 138 decisions in 19 games. The exploratory 95% interval was +3.23 to +15.57 points. The 2024 gap was +5.63 points. Comparing two positive gaps is a clue worth investigating. It cannot identify a coach’s intrinsic appetite for risk.

**Why draw games?** Decisions from one game share opponent, weather, injuries and strategy. Within each eligible team-season, total actual attempts, expected attempts and choices per game. Draw the same number of games with replacement, sum each column, then divide actual minus expected by total choices. Repeat 2,000 times with seed 11 and take the 2.5th and 97.5th percentiles. Require at least 30 choices and 10 games to suppress very sparse comparisons.

The procedure holds the model fixed. It omits uncertainty from training, possible dependence across games and corrections for examining multiple teams. Chicago was selected after inspecting the table. The league itself exceeded forecasts by 2.28 points. A team gap can reflect league drift, unmodeled conditions or selection into fourth down. The raw 30.4% trailing versus 13.2% leading comparison also mixes different clocks and field positions. A credible causal claim would need a defensible source of independent variation or an experiment and explicit assumptions.

## Reliability, privacy and a demo plan

1. Run `python -m pytest -q`. The local run passed 17 offline cases. Synthetic play fixtures exercise invalid fields, exclusions, IDs, SQL totals, feature selection, chronological splits, prediction bounds, repeatability and a known bootstrap result.
2. Run the historical pipeline separately. CI fixtures cannot detect a changed upstream definition or guarantee that historical probabilities remain calibrated.
3. Launch `python -m streamlit run app.py --server.address 127.0.0.1`. Hover over the heatmap for sample counts, select a team, switch between 2024 and 2025, and show the league calibration chart. Earlier seasons lack out-of-sample comparisons. Try a distance greater than yards to goal to demonstrate validation.
4. Keep play files local. The pipeline uses fixed public URLs, no account credentials and a limited column list. The interface accepts bounded controls rather than arbitrary SQL. File fingerprints support reproducibility but do not authenticate an upstream publisher. Public deployment would call for resource limits, dependency review and a consistent versioned data snapshot.

## Interview drills

**Why does a high AUC coexist with underprediction?**
A monotone shift can lower every probability while preserving the ordering. I would monitor mean error and calibration by context. I could fit a recalibration step on a later validation window and evaluate on a fresh untouched season.

**Why leave out team identity?**
A model that memorizes each team’s past aggressiveness could absorb the differences I want to examine. For pure forecasting I would test team history constructed only from earlier games.

**Would you advise Chicago to go less often?**
No. The model estimates behavior. I would need action-specific outcome estimates, credible counterfactual assumptions and a definition of value before comparing strategies.

**How would you transfer this to product analytics?**
For a checkout funnel, define the eligible decision as seeing a shipping offer. Forecast acceptance using information available at display time. Compare cohorts after accounting for basket size and region. Randomize a proposed offer to estimate its effect. In fintech, a similar approach could forecast voluntary feature adoption while explicitly auditing segment calibration and sensitive inputs.

**What would you implement next?**
I would quantify selection from penalty exclusions, add pregame kicker range and weather where available, use rolling validation windows and compare partial pooling across teams against raw gaps. I would reserve a fresh future season before selecting a revision.

## Practice without AI

- Write SQL from memory to recover the 2025 league go rate from team attempts and counts. Check that you get about 23.84%. Explain why averaging team percentages differs.
- For predictions [.2, .6, .9] and labels [0, 1, 0], calculate the Brier score and AUC by hand. Check against about .337 and .5.
- Create a fixture containing a timeout, an ensuing punt and a duplicated punt. Predict which check fails first and explain how to repair the input.
- Write a game bootstrap using a plain Python loop. Compare its interval with the vectorized version and explain why different random draws can yield different endpoints.
- Draw a causal diagram connecting score, time, opponent quality and action. Highlight a missing variable that could explain an apparent team effect.
- Give a two-minute demo without slides. End by explaining one compelling finding, one limitation and one decision the dashboard cannot justify.
