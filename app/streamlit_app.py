from __future__ import annotations

from datetime import date
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

from db.database import load_results, save_results
from pipeline.masking import mask_personal_info
from pipeline.normalize import normalize_parsed_items
from pipeline.ocr import join_texts_normalized, run_ocr
from pipeline.parser import LlmParseError, parse_ocr_text_to_items
from pipeline.preprocess import preprocess_image


st.set_page_config(page_title="내건강한눈에", layout="wide")


def _format_reference_range(row: pd.Series) -> str:
    u = row.get("unit")
    if u is not None and pd.notna(u):
        u = str(u).strip()
    else:
        u = ""
    rmin, rmax = row.get("reference_min"), row.get("reference_max")
    has_min = pd.notna(rmin)
    has_max = pd.notna(rmax)
    if not has_min and not has_max:
        return "—"
    if has_min and has_max:
        body = f"{rmin}–{rmax}"
    elif has_min:
        body = f"≥ {rmin}"
    else:
        body = f"≤ {rmax}"
    return f"{body} {u}".strip() if u else body


def _reference_range_by_item(view: pd.DataFrame) -> dict[str, str]:
    out: dict[str, str] = {}
    if view.empty:
        return out
    for item in sorted(view["item"].dropna().astype(str).unique()):
        sub = view[view["item"] == item].sort_values("exam_date")
        chosen: pd.Series | None = None
        for _, row in sub.iloc[::-1].iterrows():
            if pd.notna(row["reference_min"]) or pd.notna(row["reference_max"]):
                chosen = row
                break
        if chosen is None:
            chosen = sub.iloc[-1]
        out[item] = _format_reference_range(chosen)
    return out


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


def _exam_date_str(v: Any) -> str:
    return pd.Timestamp(v).strftime("%Y-%m-%d")


def _render_table(df: pd.DataFrame) -> None:
    if df.empty:
        st.info("저장된 결과가 없습니다.")
        return

    cats = ["전체"] + sorted(df["category"].dropna().unique().tolist())
    selected = st.selectbox("카테고리", cats, index=0)
    view = df if selected == "전체" else df[df["category"] == selected]

    date_opts = sorted({_exam_date_str(d) for d in view["exam_date"].dropna()})
    if not date_opts:
        st.info("표시할 검사일이 없습니다.")
        return

    default_one = [date_opts[-1]]
    picked_dates = st.multiselect(
        "검사일 (최대 3개, 여러 날짜 비교)",
        options=date_opts,
        default=default_one,
        max_selections=3,
    )
    if not picked_dates:
        st.warning("검사일을 1개 이상 선택하세요.")
        return

    picked_set = set(picked_dates)
    view_dates = view[view["exam_date"].map(_exam_date_str).isin(picked_set)].copy()

    pivot = _pivot_results(view_dates)
    status_pivot = _status_matrix(view_dates)
    ref_map = _reference_range_by_item(view_dates)
    ref_col = [ref_map.get(str(i), "—") for i in pivot.index]
    display = pd.DataFrame({"정상수치": ref_col}, index=pivot.index)
    display = pd.concat([display, pivot], axis=1)

    date_cols = list(pivot.columns)

    def styler_apply(x: pd.DataFrame) -> pd.DataFrame:
        styles = pd.DataFrame("", index=x.index, columns=x.columns)
        for r in x.index:
            for c in date_cols:
                s = None
                if r in status_pivot.index and c in status_pivot.columns:
                    s = status_pivot.loc[r, c]
                if s == "high":
                    styles.loc[r, c] = "color: #c62828; font-weight: 600"
                elif s == "low":
                    styles.loc[r, c] = "color: #1565c0; font-weight: 600"
        return styles

    st.dataframe(
        display.style.apply(styler_apply, axis=None),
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

    # DB에 있는 모든 검사일 (오름차순) — 항목별로 점이 있는 날만 쓰면 날짜가 누락됨
    all_date_strs = sorted({_exam_date_str(d) for d in df["exam_date"].dropna()})
    if not all_date_strs:
        st.info("검사일 데이터가 없습니다.")
        return

    item = st.selectbox("항목", items, index=0)
    sub = df[df["item"] == item].copy()
    if sub.empty:
        st.info("이 항목에 저장된 데이터가 없습니다.")
        return

    sub["_xday"] = sub["exam_date"].map(_exam_date_str)
    sub = sub.sort_values("exam_date").drop_duplicates("_xday", keep="last")
    by_day = sub.set_index("_xday")

    y_list: list[float] = []
    for d in all_date_strs:
        if d not in by_day.index:
            y_list.append(float("nan"))
            continue
        y_list.append(float(pd.to_numeric(by_day.loc[d, "value"], errors="coerce")))
    y_series = pd.Series(y_list, dtype="float64")

    unit = sub["unit"].dropna().astype(str).unique()
    unit_label = unit[0] if len(unit) > 0 else ""

    fig = go.Figure()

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

    fig.add_trace(
        go.Scatter(
            x=all_date_strs,
            y=y_series,
            mode="lines+markers",
            name=item,
            marker=dict(size=9),
            line=dict(width=2),
            connectgaps=False,
        )
    )

    ab_x: list[str] = []
    ab_y: list[float] = []
    for d in all_date_strs:
        if d not in by_day.index:
            continue
        row = by_day.loc[d]
        yn = pd.to_numeric(row["value"], errors="coerce")
        if pd.isna(yn):
            continue
        st_val = row["status"]
        if st_val in ("high", "low"):
            ab_x.append(d)
            ab_y.append(float(yn))

    if ab_x:
        fig.add_trace(
            go.Scatter(
                x=ab_x,
                y=ab_y,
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
        xaxis=dict(
            type="category",
            categoryorder="array",
            categoryarray=all_date_strs,
            tickangle=-35,
        ),
    )

    st.plotly_chart(fig, use_container_width=True)


def _run_pipeline(images: list[Image.Image], exam_date: str, progress: st.delta_generator.DeltaGenerator) -> list[dict[str, Any]]:
    all_items: list[dict[str, Any]] = []
    for idx, img in enumerate(images, start=1):
        progress.info(f"[{idx}/{len(images)}] 전처리 중...")
        pre = preprocess_image(img)

        progress.info(f"[{idx}/{len(images)}] OCR 중...")
        ocr_res = run_ocr(pre.image_bgr)
        ocr_text = join_texts_normalized(ocr_res.texts)

        progress.info(f"[{idx}/{len(images)}] 개인정보 마스킹 중...")
        masked = mask_personal_info(ocr_text).text

        progress.info(f"[{idx}/{len(images)}] 파싱 중(Groq)...")
        items = parse_ocr_text_to_items(masked, exam_date=exam_date)
        all_items.extend(items)

    return normalize_parsed_items(all_items)


st.sidebar.header("업로드")
uploaded = st.sidebar.file_uploader("검사 결과지 이미지 (여러 장 가능)", type=["jpg", "jpeg", "png"], accept_multiple_files=True)
exam_date = st.sidebar.date_input("검사일", value=date.today())
start = st.sidebar.button("분석 시작", type="primary", disabled=not uploaded)

progress_box = st.sidebar.empty()

if start and uploaded:
    try:
        images = [Image.open(f).convert("RGB") for f in uploaded]
        items = _run_pipeline(images, exam_date=exam_date.isoformat(), progress=progress_box)
        # DB 유니크 키(exam_date, item)와 표 열이 사이드바 검사일과 일치하도록 고정 (LLM이 다른 날짜를 넣는 경우 방지)
        exam_str = exam_date.isoformat()
        for it in items:
            it["exam_date"] = exam_str
        progress_box.info("저장 중...")
        save_results(items)
        progress_box.success("저장 완료")
    except LlmParseError as e:
        progress_box.error(f"LLM 파싱 실패: {e}")
    except RuntimeError as e:
        progress_box.error(f"OCR 실패: {e}")
    except Exception as e:  # noqa: BLE001
        progress_box.error(f"처리 실패: {e}")


st.title("🍀검사결과🍀")
df = load_results()

tab1, tab2 = st.tabs(["검사 결과 표", "추이 그래프"])
with tab1:
    _render_table(df)
with tab2:
    _render_trend(df)

