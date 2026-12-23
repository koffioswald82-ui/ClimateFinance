# Databricks notebook source
"""Publish a new, immutable research snapshot in Unity Catalog."""

import re
from pathlib import Path
import pandas as pd
from pyspark.sql import functions as F

dbutils.widgets.text("root", "/Volumes/main/climate/research")
dbutils.widgets.text("schema", "main.climate")
dbutils.widgets.text("snapshot", "ppi2024")
root = Path(dbutils.widgets.get("root"))
schema = dbutils.widgets.get("schema")
snapshot = dbutils.widgets.get("snapshot")
assert re.fullmatch(r"[a-zA-Z_]\w*\.[a-zA-Z_]\w*", schema)
assert re.fullmatch(r"[a-zA-Z_]\w*", snapshot)
assert str(root).startswith("/Volumes/")

# COMMAND ----------
raw = pd.read_stata(root / "data/ppi.dta")[
    [
        "ID",
        "IY",
        "FCY",
        "country",
        "income",
        "capacity",
        "technol",
        "pcapacity",
        "investment",
    ]
]
for col in raw.select_dtypes(include="category"):
    raw[col] = raw[col].astype(str)
bronze = spark.createDataFrame(raw)
eligible = bronze.filter(
    (F.col("capacity") == "MW")
    & (F.col("IY") == F.col("FCY"))
    & F.col("technol").isin(
        "Solar PV", "Small Hydro (<50MW)", "Wind, onshore", "Biomass"
    )
    & (F.col("investment") > 0)
    & (F.col("pcapacity") > 0)
    & ~F.isnan("investment")
    & ~F.isnan("pcapacity")
)
unique = eligible.groupBy("ID").count().filter("count = 1").select("ID")
silver = eligible.join(unique, "ID").withColumn(
    "usd_m_per_mw", F.col("investment") / F.col("pcapacity")
)
weights = (
    spark.read.option("header", True)
    .option("inferSchema", True)
    .csv(str(root / "results/weights.csv"))
)
gold = silver.filter("IY = 2024").join(weights.select("ID", "Balanced"), "ID")
assert silver.count() == 2225 and gold.count() == 151
assert abs(gold.agg(F.sum("Balanced")).first()[0] - 1) < 1e-6
for name, frame in [("raw", bronze), ("clean", silver), ("balanced", gold)]:
    frame.write.format("delta").mode("errorifexists").saveAsTable(
        f"{schema}.{snapshot}_{name}"
    )
display(
    gold.groupBy("country")
    .agg(F.sum("Balanced").alias("share"))
    .orderBy(F.desc("share"))
)
