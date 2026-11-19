# nfl_qb_mlops

## Pipeline overview

Three stages on Databricks, each a script in `src/`, each writing a governed Unity Catalog object the next stage reads.

```mermaid
flowchart LR
    A[nflverse play-by-play<br/>parquet per season] --> B[UC volume<br/>workspace.nfl.raw]
    B --> C[(pbp_raw<br/>bronze Delta table)]
    C --> D[(qb_weekly<br/>feature table)]
    D --> E[Walk-forward backtest<br/>baseline vs shrinkage]
    E --> F[MLflow experiment<br/>nested runs + results artifact]
    D --> G[Final fit<br/>latest season]
    G --> H[UC model<br/>qb_epa_shrinkage@champion]
```

| Stage | Script | Output | What it does |
| --- | --- | --- | --- |
| Ingest | `src/ingest/ingest_pbp.py` | `workspace.nfl.pbp_raw` | Lands each season's play-by-play in a volume and writes it to a bronze Delta table |
| Features | `src/features/build_qb_weekly.py` | `workspace.nfl.qb_weekly` | Aggregates QB dropbacks to one row per passer per week |
| Model | `src/models/train_shrinkage.py` | MLflow experiment, `workspace.nfl.qb_epa_shrinkage` | Backtests the shrinkage model against a raw-average baseline and registers it |

### Ingest

- **Idempotent:** downloads stream to a temp file and are renamed into place, and each season is written with `replaceWhere`, so re-runs replace a season instead of duplicating it.
- **Validated before writing:** required columns present, only the requested season, no null play keys, `(game_id, play_id)` unique.
- **Schema drift handled:** nflverse occasionally changes a column type between seasons (`goal_to_go` arrived as a double in 2024 after being an integer). Incoming columns are cast to the table's existing types, and every cast is logged.
- **Traceable:** `_source_file` and `_ingested_at` record where each row came from and when.

### Features

- **What counts:** regular-season dropbacks (passes, sacks and scrambles), excluding kneels and spikes, measured with `qb_epa` and attributed by `passer_id` so scrambles stay with the QB.
- **Small samples kept on purpose:** a 2-dropback week gets a row. Deciding how much to trust it is the model's job.
- **Feature table:** grain and dropback totals are checked before writing, and a primary key on `(passer_id, season, week)` makes it a Unity Catalog feature table.

### Model

- **Hierarchical Bayesian shrinkage (PyMC):** each QB's true EPA per dropback is drawn from a league distribution, and each week's average is observed with noise `sigma / sqrt(n_dropbacks)`. Low-volume weeks get wide likelihoods and are pulled toward the league mean; how much shrinkage to apply is learned from the data, not hand-tuned.
- **Walk-forward backtest:** for each week from week 4 on, both models train only on earlier weeks of that season and predict that week, scored on QB-weeks with at least 15 dropbacks.
- **MLflow tracking:** a parent run holds the config and head-to-head improvement; nested runs hold each model's metrics; the full per-prediction results are logged as an artifact.
- **Lightweight serving:** the registered model is a custom `pyfunc` that looks up posterior means, with the league mean for unseen passers. PyMC runs only at training time, so serving needs only pandas. It is registered with a signature and served through the `champion` alias.

### Running it

On Databricks (Free Edition works) with serverless compute, add the repo as a Git folder, then run in order:

1. `src/ingest/setup.sql`: creates the `nfl` schema and `raw` volume
2. `src/ingest/ingest_pbp.py`
3. `src/features/build_qb_weekly.py`
4. `src/models/train_shrinkage.py`: installs PyMC in its first cell; the full backtest fits the model about 40 times, so expect a long run

## Results
A hierarchical Bayesian model shrinks each quarterback’s weekly EPA per dropback toward the league mean in proportion to sample size. In a walk-forward backtest over 2022–2024, it cut MAE by 8.5% and RMSE by 11% versus raw dropback-weighted averages, beating the baseline in all three seasons. Weekly EPA is dominated by play-to-play noise (a ~0.22 MAE floor even with perfect knowledge of QB quality), so most of the reducible error is gone.

