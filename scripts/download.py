"""Baixa o dataset público (CC0) do Kaggle para data/raw."""
import io, urllib.request, zipfile
from pathlib import Path

URL = "https://www.kaggle.com/api/v1/datasets/download/advaypatil/youtube-statistics"
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
FILES = ("videos-stats.csv", "comments.csv")

RAW.mkdir(parents=True, exist_ok=True)
with urllib.request.urlopen(URL, timeout=120) as r:
    z = zipfile.ZipFile(io.BytesIO(r.read()))
for name in FILES:  # só os nomes esperados
    (RAW / name).write_bytes(z.read(name))
    print("ok", RAW / name)
