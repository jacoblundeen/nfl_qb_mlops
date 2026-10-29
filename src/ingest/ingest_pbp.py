# Databricks notebook source
# /// script
# [tool.databricks.environment]
# environment_version = "6"
# ///
"""
ingest_pbp.py — land nflverse play-by-play in Unity Catalog as a Delta table.

Pipeline (one pass per season):
    GitHub release (parquet)  ->  UC volume /Volumes/<catalog>/nfl/raw/pbp/  ->  <catalog>.nfl.pbp_raw (Delta)

Why it's built this way
    * Bronze layer: keep every column nflverse ships; filtering to QBs happens later in features/.
    * Idempotent: re-running a season replaces that season only, never duplicates it.
    * Traceable: every row records which file it came from and when it was loaded.

How to use this file
    The plumbing (config, logging, orchestration) is done. Five TODOs are yours.
    Work them in order; each one runs on its own in its own cell, so you can test as you go.
    Exam tie-ins are flagged with [EXAM].

Run it from the Git folder: open the file, attach serverless compute, Run all.
Later it becomes the first task of a Lakeflow Job.
"""

# COMMAND ----------

import logging
import os
import shutil
import urllib.request
from pathlib import Path

from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ingest_pbp")

spark = SparkSession.builder.getOrCreate()

# COMMAND ----------

# ---- Config ---------------------------------------------------------------
CATALOG = "workspace"          # change if SELECT current_catalog() returned something else
SCHEMA = "nfl"
TABLE = f"{CATALOG}.{SCHEMA}.pbp_raw"
VOLUME_DIR = Path(f"/Volumes/{CATALOG}/{SCHEMA}/raw/pbp")

SEASONS = [2022, 2023, 2024]   # match the original backtest seasons
SOURCE_URL = (
    "https://github.com/nflverse/nflverse-data/releases/download/"
    "pbp/play_by_play_{season}.parquet"
)

# Columns the rest of the capstone depends on. If nflverse ever drops one, fail loudly here,
# not three steps later in the model.
REQUIRED_COLUMNS = [
    "game_id", "play_id", "season", "week", "season_type",
    "posteam", "passer_player_id", "passer_player_name",
    "qb_dropback", "epa", "pass_attempt", "sack",
]

# COMMAND ----------

def download_season(season: int, dest_dir: Path, overwrite: bool = False) -> Path:
    """Download one season's parquet into the volume and return its path."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / f"play_by_play_{season}.parquet"
    if dest.exists() and not overwrite:
        log.info(f"Skipping {season} (already exists)")
        return dest
    url = SOURCE_URL.format(season=season)
    tmp = dest.with_suffix(".tmp")
    log.info(f"Downloading {season} to {dest}")
    """Write to a temp file first so a failed download never leaves a partial file at the real path."""
    with urllib.request.urlopen(url) as response, open(tmp, "wb") as out_file:
        shutil.copyfileobj(response, out_file)
    os.replace(tmp, dest)
    return dest

# COMMAND ----------

def read_season(path: Path) -> DataFrame:
    """Read one landed parquet file and add lineage columns."""
    df = spark.read.parquet(str(path))
    df_with_lineage = (
        df.withColumn("_source_file", F.col("_metadata.file_path"))
        .withColumn("_ingested_at", F.current_timestamp())
    )
    return df_with_lineage
    # why - read the file with Spark and add two lineage columns:
    #   _source_file  : the file each row came from
    #   _ingested_at  : when this load ran

# COMMAND ----------

def validate(df: DataFrame, season: int) -> None:
    """Fail fast if the season's data isn't what the rest of the pipeline expects."""
    # Check 1: every required column is present.
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    n_rows = df.count()
    if missing:
        raise ValueError(f"{season}: missing required columns {missing}")
    # Check 2: season does not contain rows from other seasons
    missing_seasons = df.filter(df["season"] != season).count()
    if missing_seasons:
        raise ValueError(f"{season} contains {missing_seasons} rows from other season.")
    # Check 3: the file contains no nulls in the play key (game_id and play_id)
    null_values = df.filter(F.col("game_id").isNull() | F.col("play_id").isNull()).count()
    if null_values > 0:
        raise ValueError(f"{season} contains {null_values} null values.")
    # Check 4: the file contains no duplicate plays (game_id, play_id)
    n_unique_plays = df.select(["game_id", "play_id"]).distinct().count()
    if n_rows != n_unique_plays:
        raise ValueError(f"{season} contains {n_rows - n_unique_plays} duplicate rows.")
    log.info(f"Validated {season} with {n_rows} rows.")

# COMMAND ----------

def write_season(df: DataFrame, season: int) -> None:
    """Write one season into the Delta table, replacing only that season."""

    # TODO 4 — write df to TABLE so that re-running 2023 replaces 2023 and leaves 2022 alone.
    #   Two cases to handle:
    #     * Table doesn't exist yet (first run): create it with a plain overwrite.
    #     * Table exists: overwrite with the `replaceWhere` option, scoped to this season.
    #   Hints: spark.catalog.tableExists(TABLE); df.write.format("delta").mode(...).option(...).saveAsTable(TABLE)
    #   Think about: nflverse sometimes adds columns in newer seasons. Which write option lets the
    #   table schema grow instead of failing? (Look up mergeSchema.)
    #   [EXAM] replaceWhere vs. MERGE INTO vs. append: know when each is the right tool.
    raise NotImplementedError("TODO 4")

# COMMAND ----------

def describe_table() -> None:
    """Document the table in Unity Catalog so others (and Catalog Explorer) know what it is."""

    # TODO 5 — run two SQL statements with spark.sql():
    #   a) A table comment explaining what pbp_raw holds and where it comes from.
    #   b) A column comment on `epa` (it's the modeling target downstream).
    #   Syntax to look up: COMMENT ON TABLE ... IS '...';  ALTER TABLE ... ALTER COLUMN ... COMMENT '...'
    #   [EXAM] Comments and tags are part of Unity Catalog governance and discovery.
    raise NotImplementedError("TODO 5")

# COMMAND ----------

def main() -> None:
    for season in SEASONS:
        log.info("Season %s: downloading", season)
        path = download_season(season, VOLUME_DIR)

        log.info("Season %s: reading %s", season, path)
        df = read_season(path)

        log.info("Season %s: validating", season)
        validate(df, season)

        log.info("Season %s: writing to %s", season, TABLE)
        write_season(df, season)

    describe_table()
    log.info("Done. %s now holds seasons %s", TABLE, SEASONS)


if __name__ == "__main__":
    main()

# COMMAND ----------

# MAGIC %md
# MAGIC ### Check yourself once it runs
# MAGIC 1. `SELECT season, COUNT(*) FROM workspace.nfl.pbp_raw GROUP BY season ORDER BY season` — three rows, ~45–50k plays each.
# MAGIC 2. Run the whole notebook a second time. The counts must not change. If they double, TODO 4 isn't idempotent.
# MAGIC 3. `DESCRIBE HISTORY workspace.nfl.pbp_raw` — one version per write. Then query an older one with `VERSION AS OF`. **[EXAM]** Delta time travel.
# MAGIC 4. Open the table in Catalog Explorer and confirm your comments from TODO 5 show up.