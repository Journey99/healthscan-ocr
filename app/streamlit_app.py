from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from db.database import get_categories, load_results, save_results
from pipeline.masking import mask_personal_info
from pipeline.ocr import join_texts, run_ocr
from pipeline.parser import LlmParseError, parse_ocr_text_to_items
from pipeline.preprocess import preprocess_image


st.set_page_config(page_title="healthscan-ocr", layout="wide")


def _status_color(status: str | None) -> str:
    if status == "high":
        return "background-color: #ffcccc"
    if status == "low":
        return "background-color: #cce5ff"
    return "background-color: white"


def _pivot_results(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    pvt = df.pivot_table(index="item", columns="exam_date", values="value_display", aggfunc="first")
    pvt = pvt.sort_index()
    # Ensure stable date ordering
    pvt = pvt.reindex(sorted(pvt.columns), axis=1)
    return pvt


def _status_matrix(df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    pvt = df.pivot_table(index="item", columns="exam_date", values="status", aggfunc="first")
    pvt = pvt.sort_index().reindex(sorted(pvt.columns), axis=1)
    return pvt


def _render_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("저장된 결과가 없습니다.")
        return

    cats = ["전체"] + sorted(df["category"].dropna().unique().tolist())
    selected = st.selectbox("카테고리", cats, index=0)
    view = df if selected == "전체" else df[df["category"] == selected]

    pivot = _pivot_results(view)
    status_pivot = _status_matrix(view)

    def styler_apply(x: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=x.index, columns=x.columns)
        for r in x.index:
            for c in x.columns:
                s = None
                if r in status_pivot.index and c in status_pivot.columns:
                    s = status_pivot.loc[r, c]
                styles.loc[r, c] = _status_color(s)
        return styles

    st.dataframe(
        pivot.style.apply(styler_apply, axis=None),
        use_container_width=True,
        height=600,
    )


def _numeric_items(df: pd.DataFrame) -> list[str]:
    if df.empty:
        return []
    vals = pd.to_numeric(df["value"], errors="coerce")
    candidates = df.loc[vals.notna(), "item"].dropna().astype(str).unique().tolist()
    return sorted(candidates)


def _render_trend(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("저장된 결과가 없습니다.")
        return

    items = _numeric_items(df)
    if not items:
        st.info("숫자형으로 변환 가능한 항목이 없습니다.")
        return

    item = st.selectbox("항목", items, index=0)
    sub = df[df["item"] == item].copy()
    sub["exam_date"] = pd.to_datetime(sub["exam_date"])
    sub = sub.sort_values("exam_date")

    y = pd.to_numeric(sub["value"], errors="coerce")
    unit = sub["unit"].dropna().astype(str).unique()
    unit_label = unit[0] if len(unit) > 0 else ""

    fig = go.Figure()

    # Normal range shading (use first non-null pair as representative)
    ref_min = pd.to_numeric(sub["reference_min"], errors="coerce")
    ref_max = pd.to_numeric(sub["reference_max"], errors="coerce")
    rmin = ref_min.dropna().iloc[0] if not ref_min.dropna().empty else None
    rmax = ref_max.dropna().iloc[0] if not ref_max.dropna().empty else None
    if rmin is not None and rmax is not None:
        fig.add_hrect(
            y0=float(rmin),
            y1=float(rmax),
            fillcolor="rgba(0, 200, 0, 0.12)",
            line_width=0,
        )

    # Highlight abnormal points
    abnormal = (sub["status"] == "high") | (sub["status"] == "low")
    fig.add_trace(
        go.Scatter(
            x=sub["exam_date"],
            y=y,
            mode="lines+markers",
            name=item,
            marker=dict(size=9),
            line=dict(width=2),
        )
    )
    if abnormal.any():
        fig.add_trace(
            go.Scatter(
                x=sub.loc[abnormal, "exam_date"],
                y=y.loc[abnormal],
                mode="markers",
                name="비정상",
                marker=dict(size=12, color="red"),
            )
        )

    fig.update_layout(
        xaxis_title="검사일",
        yaxis_title=f"값 ({unit_label})" if unit_label else "값",
        height=520,
        margin=dict(l=30, r=30, t=30, b=30),
    )

    st.plotly_chart(fig, use_container_width=True)


def _run_pipeline(images: list[Image.Image], exam_date: str, progress: st.delta_generator.DeltaGenerator) -> list[dict[str, Any]]:
    all_items: list[dict[str, Any]] = []
    for idx, img in enumerate(images, start=1):
        progress.info(f"[{idx}/{len(images)}] 전처리 중...")
        pre = preprocess_image(img)

        progress.info(f"[{idx}/{len(images)}] OCR 중...")
        ocr_res = run_ocr(pre.image_bgr)
        ocr_text = join_texts(ocr_res.texts)

        progress.info(f"[{idx}/{len(images)}] 개인정보 마스킹 중...")
        masked = mask_personal_info(ocr_text).text

        progress.info(f"[{idx}/{len(images)}] 파싱 중(Gemini)...")
        items = parse_ocr_text_to_items(masked, exam_date=exam_date)
        all_items.extend(items)

    return all_items


st.sidebar.header("업로드")
uploaded = st.sidebar.file_uploader("검사 결과지 이미지 (여러 장 가능)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
exam_date = st.sidebar.date_input("검사일", value=date.today())
start = st.sidebar.button("분석 시작", type="primary", disabled=not uploaded)

progress_box = st.sidebar.empty()

if start and uploaded:
    try:
        images = [Image.open(f).convert("RGB") for f in uploaded]
        items = _run_pipeline(images, exam_date=exam_date.isoformat(), progress=progress_box)
        progress_box.info("저장 중...")
        save_results(items)
        progress_box.success("저장 완료")
    except RuntimeError as e:
        progress_box.error(f"OCR 실패: {e}")
    except LlmParseError as e:
        progress_box.error(f"LLM 파싱 실패: {e}")
    except Exception as e:  # noqa: BLE001
        progress_box.error(f"처리 실패: {e}")


st.title("healthscan-ocr")
df = load_results()

tab1, tab2 = st.tabs(["검사 결과 표", "추이 그래프"])
with tab1:
    _render_table(df)
with tab2:
    _render_trend(df)

