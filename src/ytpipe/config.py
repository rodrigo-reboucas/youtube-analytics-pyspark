import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RAW, BRONZE, SILVER, GOLD = (ROOT / "data" / d for d in ("raw", "bronze", "silver", "gold"))
SNAPSHOT = "2022-08-25"   # dia seguinte à publicação mais recente da base (2022-08-24)
MIN_AGE_DAYS = 30         # corte da análise de robustez
MIN_VIDEOS = 20           # mínimo de vídeos com 30+ dias para o tema entrar no ranking
HIDDEN = -1               # a fonte usa -1 para métrica oculta/desativada


def get_spark(app="youtube-analytics"):
    # workers com o mesmo Python do driver
    os.environ.setdefault("PYSPARK_PYTHON", sys.executable)
    os.environ.setdefault("PYSPARK_DRIVER_PYTHON", sys.executable)
    from pyspark.sql import SparkSession
    return (SparkSession.builder.appName(app).master("local[*]")
            .config("spark.sql.shuffle.partitions", "8")
            .config("spark.sql.session.timeZone", "UTC")
            .config("spark.ui.enabled", "false")
            .config("spark.driver.bindAddress", "127.0.0.1")
            .config("spark.driver.host", "127.0.0.1").getOrCreate())
