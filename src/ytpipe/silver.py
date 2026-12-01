"""Silver: tipos, métricas ocultas, duplicatas e qualidade."""
from pyspark.sql import Window, functions as F
from .config import HIDDEN, SNAPSHOT


def _metric(c):
    """-1 (oculto) vira nulo. Long, porque há vídeo acima do limite do int."""
    return F.when(F.col(c) == HIDDEN, None).otherwise(F.col(c)).cast("long")


def clean_videos(df):
    df = (df.filter(F.col("video_id").isNotNull())
          .withColumn("likes", _metric("likes")).withColumn("comments", _metric("comments"))
          .withColumn("views", _metric("views"))
          .withColumn("published_at", F.to_date("published_at"))
          .withColumn("age_days", F.datediff(F.lit(SNAPSHOT), "published_at")))
    # 12 vídeos aparecem em 2 temas, às vezes com métricas diferentes: fica a linha de mais views
    w = Window.partitionBy("video_id").orderBy(F.desc_nulls_last("views"), F.asc("row_id"))
    df = df.withColumn("_rn", F.row_number().over(w)).filter("_rn = 1").drop("_rn", "row_id")
    ok = (F.col("views") > 0) & F.col("likes").isNotNull() & F.col("comments").isNotNull()
    return df.withColumn("engagement", F.when(ok, (F.col("likes") + F.col("comments")) / F.col("views")))


def clean_comments(df):
    return (df.filter(F.col("video_id").isNotNull() & F.col("comment").isNotNull())
            .withColumn("sentiment", F.col("sentiment").cast("int"))
            .withColumn("comment_likes", F.col("likes").cast("long")).drop("likes", "row_id")
            .dropDuplicates(["video_id", "comment"]))


def check(videos, comments):
    """Falha o pipeline se a Silver violar uma regra."""
    problems = {
        "video_id duplicado": videos.count() - videos.select("video_id").distinct().count(),
        "data nula": videos.filter("published_at is null").count(),
        "métrica negativa": videos.filter("likes < 0 or comments < 0 or views < 0").count(),
        "sentimento fora de 0-2": comments.filter("sentiment is null or sentiment not in (0,1,2)").count(),
        "comentário órfão": comments.join(videos, "video_id", "left_anti").count(),
    }
    bad = {k: v for k, v in problems.items() if v}
    if bad:
        raise ValueError(f"Silver inválida: {bad}")
