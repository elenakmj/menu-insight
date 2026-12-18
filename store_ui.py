"""Streamlit UI for store-specific data uploads and retrained forecasts."""
from __future__ import annotations

import hashlib
from math import ceil

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from store_forecast import (
    demo_store_csv, fit_and_predict, guess_column, normalize_sales,
    prepare_weekly, read_uploaded,
)

DARK = "#26483E"
PURPLE = "#287E69"
ORANGE = "#EC8A65"


def themed(fig, height=340):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(t=22,b=15,l=14,r=12),
        plot_bgcolor="white", paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color=DARK, size=12), legend_title_text="",
    )
    fig.update_xaxes(showgrid=False)
    fig.update_yaxes(gridcolor="#E7EEE7")
    return fig


def render_custom_app():
    st.markdown('''<div class="title-banner"><div class="label">STORE DATA · DEMAND FORECAST</div>
        <h1>매장 수요 분석</h1>
        <p>판매 기록을 업로드하면 매장별·메뉴별 주간 수요를 학습하고, 다음 주 준비 계획을 만들어 줍니다.</p>
        </div>''', unsafe_allow_html=True)

    st.markdown('<div class="step-guide"><div><strong>01 · 판매 기록</strong><small>CSV·Excel 업로드 또는 샘플 체험</small></div><div><strong>02 · 수요 분석</strong><small>판매 패턴 분석 및 모델 비교</small></div><div><strong>03 · 준비 계획</strong><small>다음 주 메뉴별 추천 수량</small></div></div>', unsafe_allow_html=True)
    st.subheader("판매 데이터 불러오기")
    st.caption("이 모드에서는 **업로드한 매장의 판매 기록으로 새 모델을 학습**합니다. Kaggle 모델을 다른 매장에 그대로 적용하지 않습니다.")
    input_mode = st.radio("데이터 준비", ["판매 데이터 업로드", "가상 카페 샘플 체험"],
                           horizontal=True, key="shop_input_mode")
    sample_bytes = demo_store_csv()
    if input_mode == "판매 데이터 업로드":
        one, two = st.columns([2, 1])
        with one:
            file = st.file_uploader("판매 데이터 CSV 또는 Excel(.xlsx)", type=["csv", "xlsx"],
                                    help="필수 열: 날짜, 메뉴, 판매수량 / 선택 열: 매장명. 행이 거래 단위여도 되고 일별 집계여도 됩니다.")
        with two:
            st.download_button("업로드 형식 예시 다운로드", sample_bytes, "판매데이터_형식예시_가상.csv", "text/csv")
        if file is None:
            st.info("판매 기록 파일을 올려 주세요. 실제 매장 데이터가 없으면 '가상 카페 샘플 체험'으로 화면을 미리 시험해 볼 수 있어요.")
            with st.expander("어떤 형식으로 업로드하나요?"):
                st.dataframe(pd.DataFrame({"날짜": ["2026-10-01", "2026-10-01", "2026-10-02"],
                                           "메뉴": ["아메리카노", "카페라테", "아메리카노"],
                                           "판매수량": [25, 18, 31], "매장": ["1호점"]*3}),
                             hide_index=True, use_container_width=True)
                st.caption("한 주 이상이 아니라 **16주 이상**의 연속된 기록을 권장합니다. 데이터가 적으면 최근 4주 평균을 사용합니다.")
            return
        rawbytes = file.getvalue()
        filename = file.name
    else:
        st.info("현재 데이터는 **실제 매장 자료가 아닌, 기능 시연용 가상 카페 매출 기록**입니다.")
        rawbytes = sample_bytes
        filename = "가상카페_샘플.csv"
        st.download_button("가상 카페 샘플 CSV 다운로드", sample_bytes, filename, "text/csv")

    key = hashlib.sha256(rawbytes + filename.encode("utf-8") + input_mode.encode("utf-8")).hexdigest()
    if st.session_state.get("shop_uploaded_key") != key:
        st.session_state.pop("shop_output", None)
        st.session_state["shop_uploaded_key"] = key
    try:
        raw = read_uploaded(rawbytes, filename)
    except Exception as exc:
        st.error(f"파일을 읽을 수 없습니다: {exc}")
        return
    if raw.empty:
        st.error("데이터가 비어 있습니다.")
        return
    st.markdown("#### 데이터 열 연결")
    st.caption("파일마다 열 이름이 다르므로 아래에서 **날짜·메뉴·판매수량**에 해당하는 열을 골라 주세요.")
    cols = list(raw.columns)
    available = ["(없음)"] + cols
    guessed_date = guess_column(cols, "date")
    guessed_menu = guess_column(cols, "menu")
    guessed_qty = guess_column(cols, "quantity")
    guessed_store = guess_column(cols, "store")
    for k, v in [("date", guessed_date), ("menu", guessed_menu), ("quantity", guessed_qty)]:
        if v is None:
            st.warning(f"'{k}'에 맞는 열을 자동으로 찾지 못했어요. 아래에서 직접 선택해 주세요.")
    # Use a distinct stable form key per uploaded file; changed files do not reuse stale values.
    with st.form(f"shop_map_{key[:16]}"):
        a,b,c,d = st.columns(4)
        with a:
            col_date = st.selectbox("날짜 열", available, index=available.index(guessed_date) if guessed_date is not None else 0)
        with b:
            col_menu = st.selectbox("메뉴 열", available, index=available.index(guessed_menu) if guessed_menu is not None else 0)
        with c:
            col_qty = st.selectbox("판매수량 열", available, index=available.index(guessed_qty) if guessed_qty is not None else 0)
        with d:
            col_store = st.selectbox("매장명 열 (선택)", available,
                                     index=available.index(guessed_store) if guessed_store is not None else 0)
        st.caption("날짜가 없는 주차는 **판매 0으로 간주**합니다. 휴무·자료 누락 주간이 많다면 먼저 데이터를 정리해 주세요.")
        drop = st.checkbox("마지막 주의 기록이 아직 끝나지 않았다면 제외", value=False,
                           help="마지막 주가 미완성이라면 주간 총판매량이 작게 기록되어 예측을 왜곡할 수 있습니다.")
        analyze = st.form_submit_button("데이터 분석 및 다음 주 수요 예측", type="primary", use_container_width=True)
    with st.expander("업로드 원본 8행 보기"):
        st.dataframe(raw.head(8), hide_index=True, use_container_width=True)

    if analyze:
        mapping = {"date": None if col_date == "(없음)" else col_date,
                   "menu": None if col_menu == "(없음)" else col_menu,
                   "quantity": None if col_qty == "(없음)" else col_qty,
                   "store": None if col_store == "(없음)" else col_store}
        try:
            with st.spinner("판매 기록을 정리하고 과거 기간으로 모델 성능을 비교하고 있습니다..."):
                sales, prep = normalize_sales(raw, mapping)
                weekly, winfo = prepare_weekly(sales, drop_last_week=drop)
                result = fit_and_predict(weekly)
                st.session_state["shop_output"] = {"weekly": weekly, "cleaning": prep,
                                                   "weekly_info": winfo, "result": result,
                                                   "uploaded_key": key, "mapping": mapping}
        except Exception as exc:
            st.session_state.pop("shop_output", None)
            st.error(f"분석을 완료하지 못했습니다: {exc}")
            return
    current = st.session_state.get("shop_output")
    if not current or current["uploaded_key"] != key:
        st.info("열을 확인한 뒤 **'데이터 분석 및 다음 주 수요 예측'** 버튼을 눌러 주세요.")
        return
    weekly, prep, winfo, report = current["weekly"], current["cleaning"], current["weekly_info"], current["result"]
    forecast = report["forecast"]

    st.divider()
    st.subheader("판매 데이터 분석")
    m1,m2,m3,m4 = st.columns(4)
    m1.metric("판매 기록", f"{prep['rows_valid']:,}행")
    m2.metric("매장", f"{weekly['store'].nunique()}곳")
    m3.metric("메뉴", f"{weekly['menu'].nunique()}개")
    m4.metric("판매 기간", f"{winfo['weeks']}주")
    if prep["rows_removed"]:
        st.warning(f"날짜·메뉴·판매수량 오류 또는 공란으로 {prep['rows_removed']}행을 제외했습니다.")
    if winfo["imputed_weeks"]:
        st.warning(f"판매 기록이 없던 메뉴별 주간 {winfo['imputed_weeks']}개를 판매량 0으로 채웠습니다. 실제로는 자료가 누락된 주간이라면 예측이 부정확할 수 있어요.")
    a,b = st.columns(2)
    week_tot = weekly.groupby("week_start", as_index=False)["quantity"].sum()
    fig = px.line(week_tot, x="week_start", y="quantity", markers=True,
                  labels={"week_start":"주간 시작일", "quantity":"판매량 합계"})
    fig.update_traces(line_color=PURPLE, marker_color=PURPLE)
    with a:
        st.markdown("**기간별 판매 흐름**")
        st.plotly_chart(themed(fig), use_container_width=True)
    menu_tot = weekly.groupby("menu", as_index=False)["quantity"].sum().nlargest(10, "quantity")
    fig = px.bar(menu_tot.sort_values("quantity"), x="quantity", y="menu", orientation="h",
                 labels={"quantity":"판매수량", "menu":"메뉴"})
    fig.update_traces(marker_color=ORANGE)
    with b:
        st.markdown("**판매량 상위 메뉴**")
        st.plotly_chart(themed(fig), use_container_width=True)

    st.divider()
    st.subheader("AI 모델 성능 비교")
    st.caption("지난 주간의 실제 판매량을 미래 정보로 사용하지 않도록 **시간 순서로 학습·검증 기간을 분리**했습니다. 기준 예측은 이전 4주 평균입니다.")
    if report["metrics"]:
        metrics = pd.DataFrame(report["metrics"])
        left,right = st.columns([1,1])
        with left:
            st.dataframe(metrics.style.format({"MAE":"{:.1f}", "WAPE (%)":"{:.1f}%"}),
                         use_container_width=True, hide_index=True)
        with right:
            fig = px.bar(metrics.sort_values("MAE", ascending=False), x="MAE", y="모델", orientation="h",
                         text="MAE", color_discrete_sequence=["#7EAC99"])
            fig.update_traces(texttemplate="%{text:.1f}", textposition="outside")
            st.plotly_chart(themed(fig, 270), use_container_width=True)
        st.info(f"검증: 최근 {report['validation_weeks']}주 · 학습 {report['rows_train']:,}행 · 검증 {report['rows_validation']:,}행 · 선택된 예측 방법: **{report['model']}**")
        if report["note"]:
            st.caption(report["note"])
    else:
        st.warning("과거 데이터가 충분하지 않아 모델을 안정적으로 비교하지 못했습니다. 현재는 **최근 4주 평균**으로 다음 주 수요를 추정합니다. 최소 16주 이상 기록을 권장합니다.")
    st.caption("MAE는 예측값과 실제값의 평균 절대 차이(판매 수량)이며, WAPE는 전체 판매량 대비 절대 오차의 비율입니다. 검증 수치는 해당 데이터의 과거 기간에만 적용됩니다.")

    st.divider()
    st.subheader("다음 주 수요 예측 · 준비 수량 추천")
    st.caption("예측 기간은 **가장 최근 완성된 주의 다음 1주**입니다. 여러 주를 한 번에 예측하거나 실제 재고를 자동 최적화하지는 않습니다.")
    v1,v2,v3 = st.columns([1.3,1.5,1])
    store_opts = sorted(forecast["store"].unique())
    with v1:
        chosen_store = st.selectbox("매장", store_opts)
    choices = forecast.loc[forecast["store"] == chosen_store]
    with v2:
        chosen_menu = st.selectbox("메뉴", sorted(choices["menu"].unique()))
    with v3:
        buffer = st.slider("준비 여유율 (%)", 0, 50, 10, step=5)
    selected = forecast.loc[(forecast["store"] == chosen_store) & (forecast["menu"] == chosen_menu)].iloc[0]
    estimated = float(selected["predicted"])
    planned = ceil(estimated*(1+buffer/100))
    mm1,mm2,mm3 = st.columns(3)
    mm1.metric("다음 주 예상 판매량", f"{estimated:,.0f}개")
    mm2.metric("추천 준비 수량", f"{planned:,}개")
    mm3.metric("적용 방식", str(selected["prediction_method"]))
    matching = weekly.loc[(weekly["store"] == chosen_store) & (weekly["menu"] == chosen_menu)].tail(20)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=matching["week_start"], y=matching["quantity"],
                             mode="lines+markers", name="과거 실제 판매량",
                             line=dict(color=PURPLE, width=3)))
    fig.add_trace(go.Scatter(x=[pd.Timestamp(selected["week_start"])], y=[estimated],
                             mode="markers", name="다음 주 예측",
                             marker=dict(color=ORANGE, size=13, symbol="diamond")))
    fig.update_layout(xaxis_title="주간 시작일", yaxis_title="메뉴 판매량")
    st.plotly_chart(themed(fig, 350), use_container_width=True)
    if int(selected["num_weeks"]) < 12:
        st.warning("해당 메뉴의 기록이 12주 미만이라 최근 4주 평균을 적용했어요. 예측 불확실성이 큽니다.")
    st.markdown("#### 매장 전체 메뉴 준비 계획")
    subset = choices.copy().sort_values("predicted", ascending=False)
    subset["recommended"] = (subset["predicted"] * (1+buffer/100)).apply(ceil).astype(int)
    out = subset[["store", "menu", "week_start", "num_weeks", "predicted", "recommended", "prediction_method"]].copy()
    out.columns = ["매장", "메뉴", "다음주_시작일", "판매기록_주수", "AI_예상판매량", "추천준비수량", "예측방법"]
    out["다음주_시작일"] = pd.to_datetime(out["다음주_시작일"]).dt.strftime("%Y-%m-%d")
    out["AI_예상판매량"] = out["AI_예상판매량"].round(1)
    st.dataframe(out, use_container_width=True, hide_index=True)
    st.download_button("준비 계획 CSV 다운로드", out.to_csv(index=False).encode("utf-8-sig"),
                       file_name="menuinsight_next_week_plan.csv", mime="text/csv", type="primary")
    st.markdown('''<div class="info-strip"><b>해석 시 주의사항</b><br>
    추천 준비 수량 = 예상 판매량 × (1 + 사용자 지정 여유율), 올림 처리. 여유율은 점주가 정하는 값이며
    학습으로 찾은 최적 발주량이 아닙니다. 재료 중량·유통기한·실재고·폐기 비용은 고려하지 않습니다.
    과거 패턴과 다른 날씨·행사·영업시간·휴무가 있으면 오차가 커질 수 있습니다.</div>''', unsafe_allow_html=True)
    st.caption("업로드한 파일은 현재 앱 세션에서 처리하며 GitHub 프로젝트에 추가되거나 모델 파일로 영구 저장되지 않습니다.")
