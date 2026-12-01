import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

GOLD = Path(__file__).parent / "data" / "gold"
st.set_page_config(page_title="Views não são engajamento", layout="wide")


@st.cache_data
def load(name):
    return pd.read_csv(GOLD / f"{name}.csv")


eng, sent, top, mod = (load(n) for n in ("engajamento", "sentimento", "top_videos", "modelo"))
meta = json.loads((GOLD / "meta.json").read_text())
rank = eng[eng.elegivel].sort_values("rank_30d")

st.title("Views não são engajamento")
st.caption(f"{meta['videos_silver']} vídeos e {meta['comentarios_silver']} comentários do YouTube, "
           "base de ago/2022. Engajamento = (likes + comentários) / views.")
a, b, c = st.columns(3)
a.metric("Tema com maior engajamento", rank.iloc[0].keyword, f"{rank.iloc[0].engajamento_mediano_30d:.1%}", delta_color="off")
b.metric("Tema com mais views", eng.sort_values("rank_views").iloc[0].keyword)
c.metric("Temas no ranking", f"{len(rank)} de {len(eng)}")

t1, t2, t3, t4 = st.tabs(["Engajamento", "Sentimento", "Vídeos", "Modelo"])
with t1:
    st.subheader("Engajamento mediano por tema")
    st.caption("Só vídeos com 30+ dias e temas com pelo menos 20 deles: vídeos novos têm taxa inflada.")
    fig = px.bar(rank.sort_values("engajamento_mediano_30d"), x="engajamento_mediano_30d", y="keyword",
                 orientation="h", height=750, hover_data=["videos_30d"],
                 labels={"engajamento_mediano_30d": "Engajamento mediano", "keyword": ""})
    fig.update_xaxes(tickformat=".1%")
    st.plotly_chart(fig, width="stretch")
with t2:
    st.subheader("Sentimento dos comentários mais relevantes")
    s = sent.sort_values("negativo").melt("keyword", ["negativo", "neutro", "positivo"], "sentimento", "parte")
    fig = px.bar(s, x="parte", y="keyword", color="sentimento", orientation="h", height=900,
                 labels={"parte": "Parte dos comentários", "keyword": ""},
                 color_discrete_map={"negativo": "#c0392b", "neutro": "#bdc3c7", "positivo": "#2471a3"})
    fig.update_xaxes(tickformat=".0%")
    st.plotly_chart(fig, width="stretch")
    st.caption("O rótulo vem da fonte e não foi validado. São cerca de 10 comentários por vídeo.")
with t3:
    k = st.selectbox("Tema", sorted(top.keyword.unique()))
    st.dataframe(top[top.keyword == k][["rank", "title", "views", "likes", "comments", "engagement"]],
                 hide_index=True, width="stretch",
                 column_config={"engagement": st.column_config.NumberColumn("engajamento", format="percent")})
    st.caption("Vídeos com 10 mil views ou mais, de qualquer idade.")
with t4:
    st.subheader("Dá para estimar o número de comentários?")
    st.dataframe(mod.groupby("modelo")[["rmse", "r2"]].agg(["mean", "std"]).round(3), width="stretch")
    st.caption("Alvo: log(1 + comentários). Cinco divisões 80/20, com ajuste feito só no treino.")
