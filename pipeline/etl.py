"""ETL pipeline — the write side of the lab.

Contract (called by the scheduler and the stage tests):

    run_etl(spark_session, input_file_dir, connections) -> None

`connections` is a dict with keys `paths`, `postgres`, `redis` — see
`pipeline/config.py` for how the scheduler and tests assemble it.

Prerequisite: `pipeline.migrate.migrate` has already prepared the analyst
store — this function assumes the schema is in place.

Invariants the stage tests enforce:
  - Incremental (stage 2): calling `run_etl` a second time over the same
    state must be a no-op — the tests drop new files between calls and
    expect only the new rows to be processed.
  - Idempotent (stage 3): the per-(day, hour) aggregate that the analyst
    query reads must match the ground truth computed directly from the
    parquet input, regardless of how many batches it arrived in.
  - Latency (stage 4): the two consumer queries in `pipeline.serving`
    must stay fast after this function returns — see the budgets in the
    stage-4 lesson.

See `stages/02-incremental-ingest/`, `stages/03-etl-analyst-store/`, and
`stages/04-backend-serving/` for the requirements that drive this module.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import psycopg2
import redis as redis_lib
from pyspark.sql import SparkSession
from pyspark.sql import functions as F


def run_etl(
    spark_session: SparkSession,
    input_file_dir: str,
    connections: dict,
) -> None:
    paths = connections["paths"]
    pg_kwargs = connections["postgres"]
    redis_kwargs = connections["redis"]

    landing = Path(paths["landing"])
    in_process = Path(paths["in_process"])
    archive = Path(paths["archive"])
    errors = Path(paths["errors"])

    # Ensure bucket directories exist
    for d in (in_process, archive, errors):
        d.mkdir(parents=True, exist_ok=True)

    # --- Stage 1: discover new files ---
    all_files = sorted(landing.glob("*.parquet"))
    if not all_files:
        return

    # Fetch already-processed filenames from Postgres (incrementality guard)
    with psycopg2.connect(**pg_kwargs) as conn, conn.cursor() as cur:
        cur.execute("SELECT filename FROM processed_files WHERE status = 'done'")
        done = {row[0] for row in cur.fetchall()}

    new_files = [f for f in all_files if f.name not in done]
    if not new_files:
        return

    # --- Stage 2: move new files to in_process (claim ownership) ---
    in_process_files = []
    for f in new_files:
        dest = in_process / f.name
        shutil.move(str(f), str(dest))
        in_process_files.append(dest)

    try:
        # --- Stage 3: read with Spark and compute hourly aggregates ---
        df = spark_session.read.parquet(*[str(f) for f in in_process_files])

        agg = (
            df
            .withColumn("trip_date", F.to_date("tpep_pickup_datetime"))
            .withColumn("hour", F.hour("tpep_pickup_datetime"))
            .groupBy("trip_date", "hour")
            .agg(F.sum("total_amount").alias("revenue"))
        )

        rows = agg.collect()

        # --- Stage 4: upsert aggregates + mark files done (single transaction) ---
        with psycopg2.connect(**pg_kwargs) as conn, conn.cursor() as cur:
            for row in rows:
                # ON CONFLICT → replace value so replays are idempotent
                cur.execute(
                    """
                    INSERT INTO hourly_revenue (trip_date, hour, revenue)
                    VALUES (%s, %s, %s)
                    ON CONFLICT (trip_date, hour)
                    DO UPDATE SET revenue = EXCLUDED.revenue
                    """,
                    (row["trip_date"], row["hour"], float(row["revenue"])),
                )

            for f in in_process_files:
                cur.execute(
                    """
                    INSERT INTO processed_files (filename, status)
                    VALUES (%s, 'done')
                    ON CONFLICT (filename)
                    DO UPDATE SET status = 'done', processed_at = now()
                    """,
                    (f.name,),
                )

        # --- Stage 5: refresh Redis avg_revenue cache (full recompute = idempotent) ---
        with psycopg2.connect(**pg_kwargs) as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT hour, AVG(revenue) FROM hourly_revenue GROUP BY hour"
            )
            averages = cur.fetchall()

        r = redis_lib.Redis(**redis_kwargs)
        for hour, avg in averages:
            r.hset("avg_revenue", f"hour:{hour}", float(avg))

        # --- Stage 6: move processed files to archive ---
        for f in in_process_files:
            shutil.move(str(f), str(archive / f.name))

    except Exception:
        # On failure move files to errors so they don't block future ticks
        for f in in_process_files:
            if f.exists():
                shutil.move(str(f), str(errors / f.name))
        raise
