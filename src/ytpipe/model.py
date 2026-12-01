"""Estima comentários em escala log. Todo ajuste ocorre só no treino (Pipeline)."""
from pyspark.ml import Pipeline
from pyspark.ml.evaluation import RegressionEvaluator
from pyspark.ml.feature import OneHotEncoder, StringIndexer, VectorAssembler
from pyspark.ml.regression import LinearRegression
from pyspark.sql import functions as F

SEEDS = (1, 2, 3, 4, 5)


def dataset(videos):
    return (videos.filter("engagement is not null and published_at is not null")
            .select("video_id", "keyword", F.log1p("comments").alias("label"),
                    F.log1p("views").alias("log_views"), F.log1p("likes").alias("log_likes"),
                    F.log1p("age_days").alias("log_age")))


def pipelines():
    def lr():
        return LinearRegression(featuresCol="x", labelCol="label")
    return {
        "views": Pipeline(stages=[VectorAssembler(inputCols=["log_views"], outputCol="x"), lr()]),
        "views+likes+idade+tema": Pipeline(stages=[
            StringIndexer(inputCol="keyword", outputCol="k", handleInvalid="keep"),
            OneHotEncoder(inputCol="k", outputCol="kv"),
            VectorAssembler(inputCols=["log_views", "log_likes", "log_age", "kv"], outputCol="x"), lr()])}


def evaluate(videos):
    data = dataset(videos).orderBy("video_id").cache()
    rows = []
    for seed in SEEDS:
        train, test = (d.cache() for d in data.randomSplit([0.8, 0.2], seed=seed))
        mean = train.agg(F.avg("label")).first()[0]
        preds = {"média (baseline)": test.withColumn("prediction", F.lit(mean))}
        preds |= {n: p.fit(train).transform(test) for n, p in pipelines().items()}
        for name, p in preds.items():
            m = lambda k: RegressionEvaluator(labelCol="label", metricName=k).evaluate(p)
            rows.append((name, seed, float(m("rmse")), float(m("r2"))))
    return rows
