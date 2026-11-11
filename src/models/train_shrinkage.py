# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# dependencies = [
#   "pymc",
#   "arviz",
# ]
# ///
"""
train_shrinkage.py — backtest the shrinkage model against a raw-average baseline, track both
in MLflow, and register the shrinkage model in Unity Catalog.

Flow:
    <catalog>.nfl.qb_weekly
        -> walk-forward backtest: for each week, fit on earlier weeks, predict that week
        -> MLflow: one parent run, nested runs for baseline and shrinkage, metrics + artifacts
        -> final fit on the latest season
        -> custom pyfunc model registered as <catalog>.nfl.qb_epa_shrinkage with alias "champion"

Why it's built this way
    * Walk-forward backtest: the model only ever sees weeks before the one it predicts, exactly
      as it would in use. Random train/test splits would leak future weeks into training.
    * Same folds for both models, scored on the same QB-weeks, so the comparison is fair.
    * The registered model is a lookup of posterior means, not a PyMC model. Serving it needs
      only pandas, so the endpoint is light and fast; PyMC runs only at training time.

Six TODOs. TODO 2 is the big one: it adapts your existing PyMC model to the EPA target.
Exam tie-ins are flagged with [EXAM].
"""

# COMMAND ----------

# MAGIC %pip install pymc arviz

# COMMAND ----------

dbutils.library.restartPython()

# COMMAND ----------

import json
import logging
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
import pymc as pm
from mlflow.models import infer_signature
from pyspark.sql import SparkSession

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger("train_shrinkage")
logging.getLogger("pymc").setLevel(logging.WARNING)  # PyMC is chatty during sampling

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# ---- Config ---------------------------------------------------------------
CATALOG = "workspace"
SCHEMA = "nfl"
FEATURE_TABLE = f"{CATALOG}.{SCHEMA}.qb_weekly"
MODEL_NAME = f"{CATALOG}.{SCHEMA}.qb_epa_shrinkage"   # [EXAM] UC models use catalog.schema.model

USER = spark.sql("SELECT current_user()").first()[0]
EXPERIMENT_PATH = f"/Users/{USER}/nfl-qb-shrinkage"

SEASONS = [2022, 2023, 2024]
FIRST_EVAL_WEEK = 4          # need a few weeks of history before predicting is meaningful
MIN_EVAL_DROPBACKS = 15      # score only weeks with enough plays for the "actual" to mean something

PYMC_SETTINGS = {"draws": 1000, "tune": 1000, "chains": 2, "random_seed": 42}

mlflow.set_registry_uri("databricks-uc")   # [EXAM] register to Unity Catalog, not the legacy workspace registry
mlflow.set_experiment(EXPERIMENT_PATH)

# COMMAND ----------

def load_weekly() -> pd.DataFrame:
    """qb_weekly is a few thousand rows, so pandas is the right tool from here on."""
    return spark.table(FEATURE_TABLE).toPandas()


def backtest_folds(weekly: pd.DataFrame):
    """Yield (season, week, history, target) for every week we score.

    history: all earlier weeks of the same season (what the model is allowed to see)
    target:  that week's QB rows with enough dropbacks to score
    """
    for season in SEASONS:
        s = weekly[weekly["season"] == season]
        for week in sorted(s["week"].unique()):
            if week < FIRST_EVAL_WEEK:
                continue
            history = s[s["week"] < week]
            target = s[(s["week"] == week) & (s["n_dropbacks"] >= MIN_EVAL_DROPBACKS)]
            yield season, week, history, target

# COMMAND ----------

def baseline_predict(history: pd.DataFrame) -> pd.Series:
    """Raw average: each QB's EPA per dropback over all weeks in history. Indexed by passer_id."""
    # Total EPA over total dropbacks weights every play equally. A plain mean of weekly
    #   averages would give a 3-dropback cameo the same weight as a 40-dropback start,
    #   letting one noisy week swing a starter's number.
    # Select the two columns before summing so the name and team strings aren't aggregated.
    grouped = history.groupby("passer_id")[["epa_sum", "n_dropbacks"]].sum()
    return grouped["epa_sum"] / grouped["n_dropbacks"]

# COMMAND ----------

def shrinkage_predict(history: pd.DataFrame) -> tuple[pd.Series, float]:
    """Fit the hierarchical model on history.

    Returns (posterior mean of each QB's true EPA per dropback indexed by passer_id,
             posterior mean of the league average).
    """

    # TODO 2 — adapt your existing PyMC model from nfl_pff_bayesian to this target.
    #   The structure carries over directly; only the inputs change:
    #     old: PFF grade per QB-week, weighted by snaps
    #     new: epa_per_dropback per QB-week, weighted by n_dropbacks
    #   The standard form, if you want to check yours against it:
    #     mu      ~ league average                         (prior centered near 0 for EPA)
    #     tau     ~ how spread out true QB quality is      (HalfNormal)
    #     sigma   ~ per-play noise                          (HalfNormal)
    #     theta_j ~ Normal(mu, tau)                         one per passer
    #     y_ij    ~ Normal(theta_j, sigma / sqrt(n_ij))     observed weekly EPA per dropback
    #   That last line is where small samples get down-weighted: few dropbacks, wide likelihood.
    #   Notes:
    #     * Map passer_id to integer indices for theta (pd.factorize does this) and keep the
    #       mapping so you can label the output Series.
    #     * Estimate one shared sigma inside the model rather than using epa_var: epa_var is
    #       null for 1-dropback weeks, and a shared sigma handles those for free.
    #     * Sample with pm.sample(**PYMC_SETTINGS, progressbar=False).
    #     * Posterior means: idata.posterior["theta"].mean(dim=("chain", "draw")).
    #   If your existing model lives in src/models/, import and reuse it instead of
    #   rewriting it here. Databricks puts the Git folder root on the import path; if the
    #   import fails, add it with sys.path.append.
    raise NotImplementedError("TODO 2")

# COMMAND ----------

def run_backtest(weekly: pd.DataFrame) -> pd.DataFrame:
    """Score both models on identical QB-weeks. Returns one row per scored QB-week."""
    rows = []
    for season, week, history, target in backtest_folds(weekly):
        base = baseline_predict(history)
        shrunk, _ = shrinkage_predict(history)
        scored = target[["season", "week", "passer_id", "n_dropbacks", "epa_per_dropback"]].copy()
        scored["pred_baseline"] = scored["passer_id"].map(base)
        scored["pred_shrinkage"] = scored["passer_id"].map(shrunk)
        rows.append(scored)
        log.info("Backtested %s week %s: %s QBs scored", season, week, len(scored))

    results = pd.concat(rows, ignore_index=True).rename(columns={"epa_per_dropback": "actual"})
    # QBs with no history this season can't be predicted by either model; drop them from both
    # so the comparison stays apples to apples.
    return results.dropna(subset=["pred_baseline", "pred_shrinkage"])

# COMMAND ----------

def compute_metrics(results: pd.DataFrame, pred_col: str) -> dict:
    """Error metrics for one model's predictions."""

    # TODO 3 — return a dict with:
    #   "mae"   mean absolute error of pred_col vs actual
    #   "rmse"  root mean squared error
    #   and per-season MAE as "mae_2022", "mae_2023", "mae_2024"
    #   MLflow metric values must be plain floats, so convert numpy types with float().
    #   Optional, worth thinking about: should a 45-dropback week count more than a 15-dropback
    #   week in the error? If you add a dropback-weighted MAE, log it alongside, not instead.
    raise NotImplementedError("TODO 3")

# COMMAND ----------

class QBShrinkageModel(mlflow.pyfunc.PythonModel):
    """Serves shrunk EPA-per-dropback estimates: a lookup of posterior means, with the league
    mean for any passer the model hasn't seen."""

    # TODO 5 — implement two methods.
    #   load_context(self, context):
    #     Read the JSON file at context.artifacts["posterior"] (written in TODO 6) and keep
    #     the per-passer estimates and the league mean on self.
    #   predict(self, context, model_input, params=None):
    #     model_input is a pandas DataFrame with a passer_id column. Return a DataFrame with
    #     passer_id and epa_per_dropback_est, using the league mean for unknown passers.
    #   [EXAM] load_context runs once when the model loads; predict runs per request. Anything
    #   expensive belongs in load_context.
    pass

# COMMAND ----------

def main() -> None:
    weekly = load_weekly()
    log.info("Loaded %s QB-weeks from %s", len(weekly), FEATURE_TABLE)
    
    results = run_backtest(weekly)
    baseline_metrics = compute_metrics(results, "pred_baseline")
    shrinkage_metrics = compute_metrics(results, "pred_shrinkage")

    # TODO 4 — track the backtest in MLflow:
    #   * One parent run named "backtest". Log the config that defines the experiment as params:
    #     SEASONS, FIRST_EVAL_WEEK, MIN_EVAL_DROPBACKS, the scored row count.
    #   * Inside it, two nested runs, "baseline" and "shrinkage". Log each model's metrics in its
    #     own run. The shrinkage run also logs PYMC_SETTINGS as params.
    #   * Back in the parent run, log:
    #       - the MAE improvement of shrinkage over baseline, as a percent, as a metric
    #       - `results` as a CSV artifact, so every prediction can be inspected later
    #   Hints: mlflow.start_run(run_name=..., nested=True); log_params / log_metrics take dicts;
    #   mlflow.log_table(results, "backtest_results.json") or write a CSV to a temp dir and
    #   mlflow.log_artifact it.
    #   [EXAM] Know parent/nested runs, params vs metrics vs artifacts vs tags, and how to
    #   compare runs side by side in the experiment UI.

    # TODO 6 — fit the production model and register it:
    #   a) Fit shrinkage_predict on the latest season's weeks only (it predicts the next week of
    #      that season, so earlier seasons would dilute it).
    #   b) Write {"league_mean": ..., "passers": {passer_id: estimate, ...}} to a JSON file
    #      in a temp directory.
    #   c) Build an input example (a small DataFrame of a few passer_ids) and infer a signature
    #      from it and the model's output.
    #   d) In a new run named "register", log the model with mlflow.pyfunc.log_model:
    #      python_model=QBShrinkageModel(), artifacts={"posterior": <json path>}, signature,
    #      input_example, registered_model_name=MODEL_NAME.
    #      Newer MLflow takes name=..., older takes artifact_path=...; check mlflow.__version__.
    #   e) Point the alias "champion" at the new version with MlflowClient().set_registered_model_alias.
    #   [EXAM] Models registered in Unity Catalog must have a signature. Aliases (champion,
    #   challenger) replaced the old Staging/Production stages.
    raise NotImplementedError("TODOs 4 and 6")


if __name__ == "__main__":
    main()

# COMMAND ----------

baseline_predict(weekly[(weekly.season == 2024) & (weekly.week < 5)]).sort_values().tail()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Check yourself once it runs
# MAGIC 1. Open the experiment (Experiments in the sidebar). Select the baseline and shrinkage runs and click Compare: shrinkage MAE should be lower, as it was in the original project.
# MAGIC 2. Open the backtest_results artifact. Sort by n_dropbacks: the gap between the two predictions should be largest for QBs with thin history.
# MAGIC 3. In Catalog Explorer, find qb_epa_shrinkage under workspace.nfl. Version 1 should carry the champion alias.
# MAGIC 4. Load it back and predict:
# MAGIC    `mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}@champion").predict(pd.DataFrame({"passer_id": ["<a real id>", "unknown"]}))`
# MAGIC    The unknown passer should get the league mean.