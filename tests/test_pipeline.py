import pytest
from ytpipe import bronze, gold, silver
from ytpipe.config import get_spark


@pytest.fixture(scope="session")
def spark():
    s = get_spark("tests")
    yield s
    s.stop()


def videos(spark, rows):
    return spark.createDataFrame(rows, bronze.VIDEOS)


def test_csv_preserva_comentario_multilinha_e_aspas(spark, tmp_path):
    f = tmp_path / "c.csv"
    f.write_text(',Video ID,Comment,Likes,Sentiment\n0,a,"linha 1\nlinha ""2"", fim",3.0,2.0\n1,b,ok,1.0,0.0\n')
    rows = bronze.read_csv(spark, f, bronze.COMMENTS).orderBy("row_id").collect()
    assert len(rows) == 2
    assert rows[0].comment == 'linha 1\nlinha "2", fim'


def test_metrica_oculta_vira_nulo_e_nao_entra_no_engajamento(spark):
    r = silver.clean_videos(videos(spark, [(0, "t", "a", "2022-01-01", "k", -1.0, 5.0, 100.0)])).first()
    assert r.likes is None and r.engagement is None and r.comments == 5


def test_views_acima_do_int_nao_satura(spark):
    r = silver.clean_videos(videos(spark, [(0, "t", "a", "2016-01-01", "k", 1.0, 1.0, 4034122271.0)])).first()
    assert r.views == 4034122271


def test_duplicata_mantem_mais_views(spark):
    df = silver.clean_videos(videos(spark, [(0, "t", "a", "2022-01-01", "x", 1.0, 1.0, 10.0),
                                            (1, "t", "a", "2022-01-01", "y", 1.0, 1.0, 20.0)]))
    assert [(r.keyword, r.views) for r in df.collect()] == [("y", 20)]


def test_engajamento_usa_mediana_e_ignora_viral(spark):
    v = silver.clean_videos(videos(spark, [
        (0, "t", "a", "2022-01-01", "k", 9.0, 1.0, 100.0), (1, "t", "b", "2022-01-01", "k", 18.0, 2.0, 100.0),
        (2, "t", "c", "2022-01-01", "k", 0.0, 0.0, 1e9)]))
    assert gold.engagement_by_keyword(v).first().engajamento_mediano == pytest.approx(0.10)


def test_sentimento_soma_um(spark):
    v = silver.clean_videos(videos(spark, [(0, "t", "a", "2022-01-01", "k", 1.0, 1.0, 10.0)]))
    c = silver.clean_comments(spark.createDataFrame(
        [(0, "a", "x", 1.0, 0.0), (1, "a", "y", 1.0, 2.0), (2, "a", "y", 1.0, 2.0)], bronze.COMMENTS))
    r = gold.sentiment_by_keyword(v, c).first()
    assert r.comentarios == 2 and r.negativo + r.neutro + r.positivo == pytest.approx(1)


def test_check_barra_comentario_orfao(spark):
    v = silver.clean_videos(videos(spark, [(0, "t", "a", "2022-01-01", "k", 1.0, 1.0, 10.0)]))
    c = silver.clean_comments(spark.createDataFrame([(0, "zzz", "x", 1.0, 0.0)], bronze.COMMENTS))
    with pytest.raises(ValueError, match="órfão"):
        silver.check(v, c)


def test_tema_com_poucos_videos_maduros_fica_fora_do_ranking(spark):
    v = silver.clean_videos(videos(spark, [
        (i, "t", f"m{i}", "2022-01-01", "maduro", 2.0, 0.0, 100.0) for i in range(20)] + [
        (100 + i, "t", f"n{i}", "2022-08-24", "novo", 9.0, 0.0, 100.0) for i in range(20)]))
    r = {x.keyword: x for x in gold.engagement_by_keyword(v).collect()}
    assert r["maduro"].rank_30d == 1 and r["novo"].rank_30d is None and r["novo"].rank_todos == 1
