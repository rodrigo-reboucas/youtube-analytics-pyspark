import json
from . import bronze, gold, model, silver
from .config import BRONZE, GOLD, RAW, SILVER, get_spark


def main():
    spark = get_spark()
    spark.sparkContext.setLogLevel("ERROR")
    for name, schema, f in (("videos", bronze.VIDEOS, "videos-stats.csv"),
                            ("comments", bronze.COMMENTS, "comments.csv")):
        bronze.read_csv(spark, RAW / f, schema).write.mode("overwrite").parquet(str(BRONZE / name))
    bv, bc = (spark.read.parquet(str(BRONZE / n)) for n in ("videos", "comments"))

    v, c = silver.clean_videos(bv), silver.clean_comments(bc)
    silver.check(v, c)
    v.write.mode("overwrite").parquet(str(SILVER / "videos"))
    c.write.mode("overwrite").parquet(str(SILVER / "comments"))
    v, c = (spark.read.parquet(str(SILVER / n)).cache() for n in ("videos", "comments"))

    GOLD.mkdir(parents=True, exist_ok=True)
    out = {"engajamento": gold.engagement_by_keyword(v).orderBy("rank_todos"),
           "sentimento": gold.sentiment_by_keyword(v, c).orderBy("keyword"),
           "top_videos": gold.top_videos(v).orderBy("keyword", "rank"),
           "modelo": spark.createDataFrame(model.evaluate(v), "modelo string, seed int, rmse double, r2 double")}
    for name, df in out.items():
        df.toPandas().to_csv(GOLD / f"{name}.csv", index=False)
    meta = {"videos_bronze": bv.count(), "videos_silver": v.count(),
            "comentarios_bronze": bc.count(), "comentarios_silver": c.count(),
            "videos_com_engajamento": v.filter("engagement is not null").count(),
            "publicado_de": str(v.agg({"published_at": "min"}).first()[0]),
            "publicado_ate": str(v.agg({"published_at": "max"}).first()[0])}
    (GOLD / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False))
    print(meta)


if __name__ == "__main__":
    main()
