# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
"""
build_qb_weekly.py — aggregate pbp_raw into one row per quarterback per week.

Pipeline:
    <catalog>.nfl.pbp_raw (bronze, one row per play)
        -> filter to QB dropbacks
        -> aggregate to QB-week
        -> <catalog>.nfl.qb_weekly (silver feature table, one row per passer per week)

Why it's built this way
    * Small samples stay in. A QB with 4 dropbacks in a week gets a row; deciding how much to
      trust that row is the shrinkage model's job, not this script's. Filtering them out here
      would throw away exactly the cases the model exists to handle.
    * Full rebuild every run. Unlike the bronze table, this is cheap to recompute from pbp_raw,
      so a plain overwrite is simpler and can never drift out of sync with its source.
    * Primary key on the grain, so Databricks Feature Engineering treats it as a feature table.

Four TODOs, in order. Test each in its own cell before wiring into main().
Exam tie-ins are flagged with [EXAM].
"""

# COMMAND ----------

import logging

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", force=True)
log = logging.getLogger("build_qb_weekly")

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# ---- Config ---------------------------------------------------------------
CATALOG = "workspace"
SCHEMA = "nfl"
SOURCE_TABLE = f"{CATALOG}.{SCHEMA}.pbp_raw"
TARGET_TABLE = f"{CATALOG}.{SCHEMA}.qb_weekly"

SEASON_TYPE = "REG"
PASSER_ID_COL = "passer_id"
PASSER_NAME_COL = "passer"
EPA_COL = "qb_epa"

# The grain of the output table: exactly one row per combination of these.
KEY_COLUMNS = ["passer_id", "season", "week"]

# COMMAND ----------

def select_dropbacks(pbp: DataFrame) -> DataFrame:
    """Keep only the plays that count toward a QB's EPA per dropback, with the columns we need."""
    # Regular season only: playoff weeks cover a handful of teams against stronger opponents,
    # which would skew week-to-week comparisons and the backtest.
    # qb_dropback covers passes, sacks and scrambles: every play where the QB made the decision.
    # Kneels and spikes are clock management, not QB performance, so they're excluded.
    # Rows without a passer ID or EPA can't be attributed or measured, so they're dropped.
    filtered = pbp.filter(
        (F.col("season_type") == SEASON_TYPE)
        & (F.col("qb_dropback") == 1)
        & (F.col("qb_kneel") == 0)
        & (F.col("qb_spike") == 0)
        & F.col(PASSER_ID_COL).isNotNull()
        & F.col(EPA_COL).isNotNull()
    )

    # passer_id (not passer_player_id) is filled on scrambles too, so a QB's runs after dropping
    # back count toward his dropbacks.
    # qb_epa (not epa) credits the QB with EPA up to the catch when a receiver fumbles afterward,
    # so the QB isn't charged for someone else's turnover.
    # Fixed output names mean downstream code doesn't depend on which source columns are chosen.
    return filtered.select(
        "season",
        "week",
        "game_id",
        "play_id",
        "posteam",
        F.col(PASSER_ID_COL).alias("passer_id"),
        F.col(PASSER_NAME_COL).alias("passer_name"),
        F.col(EPA_COL).alias("epa"),
    )

# COMMAND ----------

def aggregate_qb_week(plays: DataFrame) -> DataFrame:
    """Roll dropbacks up to one row per passer per week."""
    # epa_per_dropback is the model's target; n_dropbacks tells the model how much to trust it.
    # epa_var stays null for 1-dropback weeks: variance needs two plays, and filling it with 0
    # would tell the model the noisiest weeks are the most precise.
    # max() instead of first() for name and team: each passer-week has one value, and max()
    # returns it the same way every run, so rebuilds are reproducible.
    df = (plays.groupBy(KEY_COLUMNS)
        .agg(
            F.count("*").alias("n_dropbacks"),
            F.sum("epa").alias("epa_sum"),
            F.avg("epa").alias("epa_per_dropback"),
            F.var_samp("epa").alias("epa_var"),
            F.max("passer_name").alias("passer_name"),
            F.max("posteam").alias("posteam")
        ) 
    )
    return df

# COMMAND ----------

def check_grain(weekly: DataFrame, plays: DataFrame) -> None:
    """Confirm the aggregate has the intended grain and didn't lose or invent plays."""
    weekly_n_rows = weekly.count()
    weekly_distinct = weekly.select(KEY_COLUMNS).distinct().count()
    plays_n_rows = plays.count()

    # One row per (passer_id, season, week) is what makes this a valid feature table:
    #   the primary key in register_as_feature_table depends on it.
    if weekly_n_rows != weekly_distinct:
        raise ValueError(f"Duplicate passer-weeks: {weekly_n_rows - weekly_distinct} rows share a key")

    # Every dropback should land in exactly one passer-week. A mismatch means the
    #   groupBy dropped rows (e.g. a null key) or double-counted them.
    n_dropbacks_total = weekly.agg(F.sum("n_dropbacks")).first()[0]
    if n_dropbacks_total != plays_n_rows:
        raise ValueError(f"Lost or invented plays: {n_dropbacks_total} dropbacks in weekly vs {plays_n_rows} plays")

    # Count passers by ID: nflfastR names are abbreviated, so two QBs can share one.
    n_passers = weekly.select("passer_id").distinct().count()
    log.info(f"Built {weekly_n_rows} passer-weeks from {plays_n_rows} dropbacks, {n_passers} distinct passers")

# COMMAND ----------

def write_table(weekly: DataFrame) -> None:
    """Rebuild the table from scratch; overwriteSchema lets the columns change as the features evolve."""
    (weekly.write.format("delta")
        .mode("overwrite")
        .option("overwriteSchema", "true")
        .saveAsTable(TARGET_TABLE))

# COMMAND ----------

def register_as_feature_table() -> None:
    """Add the key constraint and comments so qb_weekly works as a Unity Catalog feature table."""

    # TODO 4 — run these with spark.sql(), using TARGET_TABLE in f-strings:
    #   a) Make each KEY_COLUMNS column NOT NULL. A primary key can't include nullable columns.
    #      Syntax to look up: ALTER TABLE ... ALTER COLUMN ... SET NOT NULL
    #   b) Add a primary key constraint on KEY_COLUMNS.
    #      Syntax to look up: ALTER TABLE ... ADD CONSTRAINT <name> PRIMARY KEY (...)
    #      Gotcha: write_table overwrites the table every run. Check whether the constraint
    #      survives an overwrite, and if adding it twice errors, make this step safe to re-run.
    #   c) A table comment (what one row is, its source, why small samples are kept) and a
    #      column comment on epa_per_dropback. No apostrophes, same lesson as ingest.
    #   [EXAM] In Unity Catalog, any Delta table with a primary key is a feature table that
    #   FeatureEngineeringClient can look up and join for training. Know that, and know that
    #   timeseries keys exist for point-in-time lookups.
    raise NotImplementedError("TODO 4")

# COMMAND ----------

def main() -> None:
    pbp = spark.table(SOURCE_TABLE)

    log.info("Selecting dropbacks from %s", SOURCE_TABLE)
    plays = select_dropbacks(pbp)

    log.info("Aggregating to passer-week")
    weekly = aggregate_qb_week(plays)

    log.info("Checking grain")
    check_grain(weekly, plays)

    log.info("Writing %s", TARGET_TABLE)
    write_table(weekly)

    register_as_feature_table()
    log.info("Done. %s rebuilt.", TARGET_TABLE)


if __name__ == "__main__":
    main()

# COMMAND ----------

check_grain(weekly.union(weekly.limit(1)), plays)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Check yourself once it runs
# MAGIC 1. Season leaders pass the smell test:
# MAGIC    `SELECT season, passer_name, SUM(epa_sum) / SUM(n_dropbacks) AS epa_db, SUM(n_dropbacks) AS db FROM workspace.nfl.qb_weekly GROUP BY season, passer_name HAVING db >= 300 ORDER BY season, epa_db DESC`
# MAGIC    The top of each season should be quarterbacks you'd expect. If a backup tops the list, recheck the filters in TODO 1.
# MAGIC 2. See why the model exists: `SELECT * FROM workspace.nfl.qb_weekly WHERE n_dropbacks < 5 ORDER BY epa_per_dropback DESC LIMIT 10`.
# MAGIC    Tiny samples produce extreme EPA per dropback. Those are the rows shrinkage pulls toward the league mean.
# MAGIC 3. Run main() twice. Row count unchanged, and the primary key still shows in Catalog Explorer.