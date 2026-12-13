"""Локальный разбор CSV с предсказаниями цены.

Запуск: streamlit run app.py
"""

import altair as alt
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Предсказания цены")
st.title("Анализ предсказаний")


def read_predictions(uploaded):
    frame = pd.read_csv(uploaded)
    if "prediction" not in frame.columns:
        st.error("В CSV нужна колонка prediction")
        st.stop()
    frame = frame.copy()
    frame["prediction"] = pd.to_numeric(frame["prediction"], errors="coerce")
    return frame.dropna(subset=["prediction"])


def histogram(frame, title):
    chart = (
        alt.Chart(frame)
        .mark_bar()
        .encode(
            alt.X("prediction:Q", bin=alt.Bin(maxbins=30), title="Предсказание"),
            alt.Y("count()", title="Число объектов"),
        )
        .properties(title=title)
    )
    st.altair_chart(chart, width="stretch")


base_file = st.file_uploader("Базовая выборка", type=["csv"])
new_file = st.file_uploader("Новая выборка", type=["csv"])

if base_file is None:
    st.write("Загрузите CSV с колонкой prediction")
    st.stop()

base = read_predictions(base_file)
st.metric("Число объектов", int(len(base)))
st.write(base["prediction"].describe().round(2))
histogram(base, "Распределение предсказаний")

quantiles = base["prediction"].quantile([0.1, 0.25, 0.5, 0.75, 0.9])
quantile_frame = quantiles.rename("prediction").reset_index()
quantile_frame.columns = ["квантиль", "prediction"]
st.bar_chart(quantile_frame, x="квантиль", y="prediction")

if new_file is not None:
    new = read_predictions(new_file)
    both = pd.concat(
        [
            base[["prediction"]].assign(выборка="базовая"),
            new[["prediction"]].assign(выборка="новая"),
        ],
        ignore_index=True,
    )
    compare = (
        alt.Chart(both)
        .mark_bar(opacity=0.65)
        .encode(
            alt.X("prediction:Q", bin=alt.Bin(maxbins=30), title="Предсказание"),
            alt.Y("count()", stack=None, title="Число объектов"),
            alt.Color("выборка:N", title="Выборка"),
        )
        .properties(title="Базовая и новая выборки")
    )
    st.altair_chart(compare, width="stretch")
    st.write(
        pd.DataFrame(
            {
                "базовая": base["prediction"].describe(),
                "новая": new["prediction"].describe(),
            }
        ).round(2)
    )
