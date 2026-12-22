import os
import sys

from .common import GOLD, ROOT
from .storage import parquet


def run():
    if not os.getenv("JAVA_HOME"):
        import jdk4py

        os.environ["JAVA_HOME"] = str(jdk4py.JAVA_HOME)
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("SPARK_LOCAL_IP", "127.0.0.1")
    from pyspark.sql import SparkSession
    from pyspark.sql import functions as f

    s = (
        SparkSession.builder.master(os.getenv("SPARK_MASTER", "local[3]"))
        .appName("olist")
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.enabled", "false")
        .config(
            "spark.driver.bindAddress", "127.0.0.1" if not os.getenv("SPARK_MASTER") else "0.0.0.0"
        )
        .config("spark.sql.shuffle.partitions", "6")
        .config("spark.sql.sources.partitionOverwriteMode", "dynamic")
        .getOrCreate()
    )
    s.sparkContext.setLogLevel("WARN")
    try:
        source = ROOT / "bronze" / "events"
        if not list(source.glob("day=*/*.parquet")):
            return
        events = s.read.parquet(str(source))
        if os.getenv("BACKFILL_FROM"):
            events = events.filter(f.col("day") >= f.lit(os.environ["BACKFILL_FROM"]).cast("date"))
        dest = ROOT / "silver" / "events"
        events.dropDuplicates(["event_id"]).repartition("day").write.partitionBy("day").mode(
            "overwrite"
        ).parquet(str(dest))
        all_events = s.read.parquet(str(dest)).dropDuplicates(["event_id"]).cache()
        daily = all_events.groupBy("day", "arm", "version").agg(
            f.countDistinct("uid").alias("users"),
            *[
                f.countDistinct(f.when(f.col("kind") == k, f.col("uid"))).alias(k)
                for k in ["view", "cart", "exposure", "purchase", "unsubscribe"]
            ],
            f.sum("amount").alias("amount"),
        )
        parquet(daily.toPandas(), GOLD / "events_daily.parquet")
        feedback = all_events.groupBy("uid", "arm", "version").agg(
            f.min(f.when(f.col("kind") == "exposure", f.col("event_time"))).alias("assigned"),
            f.max(f.when(f.col("kind") == "purchase", f.col("event_time"))).alias("last_purchase"),
        )
        parquet(feedback.toPandas(), GOLD / "feedback.parquet")
        all_events.unpersist()
    finally:
        s.stop()


if __name__ == "__main__":
    run()
