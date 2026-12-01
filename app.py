import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

GOLD = Path(__file__).parent / "data" / "gold"
st.set_page_config(page_title="Views não são engajamento", layout="wide")


LIDER, VIRAL, NEUTRO = "#0b6e4f", "#d35400", "#c9ced6"


def milhar(n):
    return f"{n:,.0f}".replace(",", ".")


def pct(x, casas=1):
    return f"{x * 100:.{casas}f}%".replace(".", ",")


@st.cache_data
def load(name):
    return pd.read_csv(GOLD / f"{name}.csv")


eng, sent, top, mod = (load(n) for n in ("engajamento", "sentimento", "top_videos", "modelo"))
meta = json.loads((GOLD / "meta.json").read_text())
rank = eng[eng.elegivel].sort_values("rank_30d")

st.title("Views não são engajamento")
st.caption(f"{milhar(meta['videos_silver'])} vídeos e {milhar(meta['comentarios_silver'])} comentários do YouTube, "
           "base de ago/2022. Engajamento = (likes + comentários) / views.")
lider = rank.iloc[0]
viral = eng.sort_values("rank_views").iloc[0]
a, b, c = st.columns(3)
a.metric("Tema com maior engajamento", lider.keyword)
a.caption(f"{pct(lider.engajamento_mediano_30d)} de engajamento mediano")
b.metric("Tema com mais views", viral.keyword)
if viral.elegivel:
    b.caption(f"{viral.rank_30d:.0f}º em engajamento, com {pct(viral.engajamento_mediano_30d)}")
c.metric("Temas no ranking", f"{len(rank)} de {len(eng)}")

t1, t2, t3, t4 = st.tabs(["Engajamento", "Sentimento", "Vídeos", "Modelo"])
with t1:
    st.subheader("Engajamento mediano por tema")
    st.caption("Só vídeos com 30+ dias e temas com pelo menos 20 deles: vídeos novos têm taxa inflada.")
    d = rank.sort_values("engajamento_mediano_30d").assign(
        rotulo=lambda x: x.engajamento_mediano_30d.map(lambda v: pct(v, 2 if v < 0.01 else 1)))
    fig = px.bar(d, x="engajamento_mediano_30d", y="keyword", orientation="h", height=750, text="rotulo",
                 custom_data=["videos_30d", "rank_views"],
                 labels={"engajamento_mediano_30d": "", "keyword": ""})
    fig.update_traces(
        marker_color=[LIDER if k == lider.keyword else VIRAL if k == viral.keyword else NEUTRO for k in d.keyword],
        textposition="outside", cliponaxis=False,
        hovertemplate="%{y}: %{text}<br>%{customdata[0]} vídeos com 30+ dias<br>"
                      "%{customdata[1]}º em views entre todos os temas<extra></extra>")
    fig.update_xaxes(visible=False)
    fig.update_layout(margin=dict(t=10))
    st.markdown(f"**{lider.keyword}** (verde): maior engajamento. "
                f"**{viral.keyword}** (laranja): mais views.")
    st.plotly_chart(fig, width="stretch")
with t2:
    st.subheader("Sentimento dos comentários mais relevantes")
    s = sent.sort_values("negativo").melt("keyword", ["negativo", "neutro", "positivo"], "sentimento", "parte")
    fig = px.bar(s, x="parte", y="keyword", color="sentimento", orientation="h", height=900,
                 labels={"parte": "Parte dos comentários", "keyword": ""},
                 color_discrete_map={"negativo": "#c0392b", "neutro": "#bdc3c7", "positivo": "#2471a3"})
    fig.update_xaxes(tickformat=".0%")
    fig.update_layout(separators=",.")
    st.plotly_chart(fig, width="stretch")
    st.caption("O rótulo vem da fonte e não foi validado. São cerca de 10 comentários por vídeo.")
with t3:
    k = st.selectbox("Tema", sorted(top.keyword.unique()))
    t = top[top.keyword == k][["rank", "title", "views", "likes", "comments", "engagement"]].copy()
    t["title"] = t["title"].map(html.unescape)  # a fonte traz &amp;, &#39; etc.
    t = t.rename(columns={"rank": "posição", "title": "título", "comments": "comentários", "engagement": "engajamento"})
    st.dataframe(t.style.format({"views": milhar, "likes": milhar, "comentários": milhar, "engajamento": pct}),
                 hide_index=True, width="stretch")
    st.caption("Vídeos com 10 mil views ou mais, de qualquer idade.")
with t4:
    st.subheader("Dá para estimar o número de comentários?")
    m = mod.groupby("modelo")[["rmse", "r2"]].mean().sort_values("r2").rename(columns={"rmse": "RMSE", "r2": "R²"})
    st.dataframe(m.style.format(lambda v: f"{v:.3f}".replace(".", ",")), width="stretch")
    st.caption("Alvo: log(1 + comentários). Média de cinco divisões 80/20, com ajuste feito só no treino.")
