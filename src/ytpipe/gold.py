"""Gold: respostas. Mediana por vídeo, para um viral não definir o tema."""
from pyspark.sql import Window, functions as F
from .config import MIN_AGE_DAYS, MIN_VIDEOS


def engagement_by_keyword(videos):
    def med(cond):
        return F.expr(f"percentile(case when {cond} then engagement end, 0.5)")
    agg = videos.groupBy("keyword").agg(
        F.count("*").alias("videos"), F.count("engagement").alias("videos_validos"),
        F.expr("percentile(views, 0.5)").alias("views_mediana"), F.sum("views").alias("views_total"),
        med("true").alias("engajamento_mediano"),
        F.expr("percentile(engagement, 0.25)").alias("engajamento_p25"),
        F.expr("percentile(engagement, 0.75)").alias("engajamento_p75"),
        F.sum(F.when(F.col("engagement").isNotNull() & (F.col("age_days") >= MIN_AGE_DAYS), 1)
              .otherwise(0)).alias("videos_30d"),
        med(f"age_days >= {MIN_AGE_DAYS}").alias("engajamento_mediano_30d"))
    agg = agg.withColumn("elegivel", F.col("videos_30d") >= MIN_VIDEOS)
    w = Window.partitionBy("elegivel").orderBy(F.desc_nulls_last("engajamento_mediano_30d"), "keyword")
    return (agg.withColumn("rank_30d", F.when(F.col("elegivel"), F.row_number().over(w)))
            .withColumn("rank_todos", F.row_number().over(
                Window.orderBy(F.desc_nulls_last("engajamento_mediano"), "keyword")))
            .withColumn("rank_views", F.row_number().over(
                Window.orderBy(F.desc("views_mediana"), "keyword"))))


def sentiment_by_keyword(videos, comments):
    # só as colunas usadas, e broadcast do lado pequeno (evita shuffle no join)
    j = comments.select("video_id", "sentiment").join(
        F.broadcast(videos.select("video_id", "keyword")), "video_id")
    share = lambda s: F.avg((F.col("sentiment") == s).cast("double"))
    return j.groupBy("keyword").agg(
        F.count("*").alias("comentarios"), share(0).alias("negativo"),
        share(1).alias("neutro"), share(2).alias("positivo"))


def top_videos(videos, n=5):
    w = Window.partitionBy("keyword").orderBy(F.desc("engagement"), "video_id")
    return (videos.filter("engagement is not null and views >= 10000")
            .withColumn("rank", F.row_number().over(w)).filter(F.col("rank") <= n)
            .select("keyword", "rank", "title", "video_id", "views", "likes", "comments", "engagement"))
