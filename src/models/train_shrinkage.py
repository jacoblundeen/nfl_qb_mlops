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
from packaging.version import Version
from mlflow import MlflowClient
from types import SimpleNamespace

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger("train_shrinkage")
logging.getLogger("pymc").setLevel(logging.WARNING)  # PyMC is chatty during sampling

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# ---- Config ---------------------------------------------------------------
dbutils.widgets.text("catalog", "workspace")
CATALOG = dbutils.widgets.get("catalog")

dbutils.widgets.text("schema", "nfl")
SCHEMA = dbutils.widgets.get("schema")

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
    """Fit the hierarchical model on history. Returns (per-passer posterior means, league mean)."""
    # 1. Data prep: PyMC needs integer indices, not passer_id strings.
    passer_idx, passers = pd.factorize(history["passer_id"])
    y = history["epa_per_dropback"].to_numpy()
    n = history["n_dropbacks"].to_numpy()

    # 2. Model
    with pm.Model():
        mu = pm.Normal("mu", mu=0.0, sigma= 0.08)        # league-average EPA per dropback
        tau = pm.HalfNormal("tau", sigma= 0.26)          # spread of true QB quality
        sigma = pm.HalfNormal("sigma", sigma= 3.0)      # per-play EPA noise
        theta = pm.Normal("theta", mu=mu, sigma=tau, shape=len(passers))
        pm.Normal("y_obs", mu=theta[passer_idx], sigma=sigma / np.sqrt(n), observed=y)
        idata = pm.sample(**PYMC_SETTINGS, progressbar=False)

    # 3. Summarize: average over chains and draws.
    theta_mean = idata.posterior["theta"].mean(dim=("chain", "draw")).to_numpy()
    mu_mean = float(idata.posterior["mu"].mean())
    # A week's average over n plays has noise sigma / sqrt(n): low-volume weeks get a wide likelihood and are pulled toward mu.
    return pd.Series(theta_mean, index=passers), mu_mean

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
    # pred_col is a column name, so one function scores both models on identical rows.
    errors = results[pred_col] - results["actual"]

    # MAE is the typical miss in EPA per dropback; RMSE weights big misses more heavily,
    #   so the two together show whether a model fails often or fails badly.
    # float(): MLflow metrics are plain floats, and this keeps every value the same type.
    metrics = {
        "mae": float(errors.abs().mean()),
        "rmse": float(np.sqrt((errors**2).mean())),
    }

    # Group by the seasons actually present, so a shortened test run never logs NaN.
    per_season = errors.abs().groupby(results["season"]).mean()
    for season, mae in per_season.items():
        metrics[f"mae_{season}"] = float(mae)

    return metrics

# COMMAND ----------

class QBShrinkageModel(mlflow.pyfunc.PythonModel):
    """Serves shrunk EPA-per-dropback estimates: a lookup of posterior means, with the league
    mean for any passer the model hasn't seen."""

    # Runs once when the model loads, so the file read happens once, not per request.
    # Direct key access: a missing key should fail at load, not silently serve league means.
    def load_context(self, context):
        with open(context.artifacts["posterior"], "r", encoding="utf-8") as f:
            posterior = json.load(f)
        self.passer_estimates = posterior["passers"]
        self.league_mean = float(posterior["league_mean"])

    # JSON keys are always strings, so IDs are cast to str before the lookup.
    # Unseen passers get the league mean: with no data, the prior is the best estimate,
    #   the same answer the hierarchical model gives a QB with zero dropbacks.
    def predict(self, context, model_input, params=None):
        estimates = (
            model_input["passer_id"]
            .astype(str)
            .map(self.passer_estimates)
            .fillna(self.league_mean)
        )
        return pd.DataFrame({
            "passer_id": model_input["passer_id"],
            "epa_per_dropback_est": estimates.astype(float),
        })

# COMMAND ----------

def main() -> None:
    weekly = load_weekly()
    log.info("Loaded %s QB-weeks from %s", len(weekly), FEATURE_TABLE)
    
    results = run_backtest(weekly)
    baseline_metrics = compute_metrics(results, "pred_baseline")
    shrinkage_metrics = compute_metrics(results, "pred_shrinkage")

    # Parent run holds what defines the experiment (config, row count) and the head-to-head result;
    #   each model gets its own nested run so the experiment UI can compare them side by side.
    #   model_type tags let runs be filtered and grouped in the UI across future experiments.
    #   PYMC_SETTINGS go only in the shrinkage run: they describe that model, not the baseline.
    #   MAE improvement lives in the parent because it's a comparison, not a property of either model.
    # The full results CSV makes every prediction inspectable later, not just the summary metrics.
    with mlflow.start_run(run_name="backtest"):
        # Log parent experiment config parameters
        mlflow.log_params({
            "seasons": SEASONS,
            "first_eval_week": FIRST_EVAL_WEEK,
            "min_eval_dropbacks": MIN_EVAL_DROPBACKS,
            "scored_row_count": len(results)
        })

        # Nested run for baseline model
        with mlflow.start_run(run_name = "baseline", nested=True):
            mlflow.set_tag("model_type", "raw_average")
            mlflow.log_metrics(baseline_metrics)
        
        # Nested run for shrinkage model
        with mlflow.start_run(run_name = "shrinkage", nested=True):
            mlflow.set_tag("model_type", "hierarchical_bayes")
            mlflow.log_metrics(shrinkage_metrics)
            mlflow.log_params(PYMC_SETTINGS)
        
        # Calculate and log MAE improvement (%) in the parent run
        base_mae = baseline_metrics["mae"]
        shrink_mae = shrinkage_metrics["mae"]
        mae_improvement = ((base_mae - shrink_mae) / base_mae) * 100.0
        mlflow.log_metric("mae_improvement", mae_improvement)

        # Save 'results' as a CSV artifact via a temporary directory
        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir, "backtest_results.csv")
            results.to_csv(csv_path, index=False)
            mlflow.log_artifact(str(csv_path))

    # Fit on the latest season only: the model predicts the next week of that season,
    #   and earlier seasons would blend in QBs and form that no longer apply.
    # The posterior is saved as plain JSON so serving needs only pandas, not PyMC.
    # Running the real model on the example both smoke-tests it and makes the signature
    #   describe what predict() actually returns. Unity Catalog requires a signature.
    # log_model runs inside the temp directory block: MLflow copies the artifact during
    #   logging, before the directory is deleted.
    # The champion alias marks the version to serve; future retrains register a new version
    #   and move the alias only if they beat it.
    latest_season = weekly["season"].max()
    latest_season_df = weekly[weekly["season"] == latest_season]
    passer_estimates, league_mean = shrinkage_predict(latest_season_df)

    posterior_payload = {
        "league_mean": float(league_mean),
        "passers": {str(pid): float(est) for pid, est in passer_estimates.items()}
    }

    with tempfile.TemporaryDirectory() as tmp_dir:
        posterior_path = Path(tmp_dir, "posterior.json")
        with open(posterior_path, "w", encoding="utf-8") as f:
            json.dump(posterior_payload, f, indent=2)

        sample_ids = list(posterior_payload["passers"].keys())[:5]
        input_example = pd.DataFrame({"passer_id": sample_ids})

        model = QBShrinkageModel()
        model.load_context(SimpleNamespace(artifacts={"posterior": str(posterior_path)}))
        sample_output = model.predict(None, input_example)

        signature = infer_signature(input_example, sample_output)

        with mlflow.start_run(run_name="register"):
            mlflow.log_param("trained_on_season", int(latest_season))
            log_kwargs = {
                "python_model": QBShrinkageModel(),
                "artifacts": {"posterior": str(posterior_path)},
                "signature": signature,
                "input_example": input_example,
                "registered_model_name": MODEL_NAME
            }

            if Version(mlflow.__version__) >= Version("3.0.0"):
                log_kwargs["name"] = "model"
            else:
                log_kwargs["artifact_path"] = "model"
            
            model_info = mlflow.pyfunc.log_model(**log_kwargs)

    client = MlflowClient()
    client.set_registered_model_alias(
        name=MODEL_NAME,
        alias="champion",
        version=model_info.registered_model_version
    )

    log.info("Registered %s version %s as champion", MODEL_NAME, model_info.registered_model_version)

if __name__ == "__main__":
    main()
