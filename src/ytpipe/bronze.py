"""Bronze: CSV -> Parquet com schema explícito, sem regra de negócio."""
from pyspark.sql.types import (DoubleType, IntegerType, StringType, StructField, StructType)

VIDEOS = StructType([
    StructField("row_id", IntegerType()), StructField("title", StringType()),
    StructField("video_id", StringType()), StructField("published_at", StringType()),
    StructField("keyword", StringType()), StructField("likes", DoubleType()),
    StructField("comments", DoubleType()), StructField("views", DoubleType())])
COMMENTS = StructType([
    StructField("row_id", IntegerType()), StructField("video_id", StringType()),
    StructField("comment", StringType()), StructField("likes", DoubleType()),
    StructField("sentiment", DoubleType())])


def read_csv(spark, path, schema):
    # multiLine + escape: comentários têm quebras de linha e aspas internas
    return (spark.read.schema(schema).option("header", True).option("multiLine", True)
            .option("quote", '"').option("escape", '"').option("mode", "FAILFAST").csv(str(path)))
