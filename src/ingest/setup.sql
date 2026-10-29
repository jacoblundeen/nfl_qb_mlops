CREATE SCHEMA IF NOT EXISTS workspace.nfl
  COMMENT 'NFL QB capstone: raw play-by-play, QB-week features, model outputs';

CREATE VOLUME IF NOT EXISTS workspace.nfl.raw
  COMMENT 'Landing zone for nflverse parquet files';