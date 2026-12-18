"""메뉴인사이트 | Kaggle 체험 + 내 가게 판매 데이터 기반 예측.

Run: streamlit run app.py
The bundled dataset and trained model let the app run without Kaggle login.
Training can be reproduced with: python train_model.py
"""
from __future__ import annotations

import json
import hmac
from math import ceil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from forecast_core import DATA_DIR, MODEL_DIR, load_joined, make_features, predict_counts

APP_TITLE = "메뉴인사이트"  # 제목을 바꾸고 싶으면 여기만 수정
APP_SUBTITLE = "메뉴별 판매량 분석과 다음 주 준비 수량 추천"
PRIMARY = "#7855B5"
DEEP = "#372454"
LAVENDER = "#ECE2FF"
PALETTE = ["#7855B5", "#AF90E6", "#D0BDF2", "#A1A3E8", "#6756A4"]

st.set_page_config(page_title=f"{APP_TITLE} | 음식 수요 예측", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root {color-scheme: light;}
[data-testid="stAppViewContainer"] {background:#FBFAFF; color:#2D2440;}
[data-testid="stSidebar"] {background:#F2EDFB; border-right:1px solid #DED3F1;}
[data-testid="stHeader"] {background:transparent;}
.block-container {padding-top: 1.25rem; padding-bottom: 3rem; max-width: 1320px;}
h1, h2, h3, h4 {color:#302047 !important; letter-spacing:-.035em;}
p, li, label, [data-testid="stMarkdownContainer"] {color:#372D49;}
[data-testid="stMetric"] {background:#FFFFFF; border:1px solid #E4DDF3; border-radius:16px; padding:16px 17px; box-shadow:0 6px 14px rgba(79,50,130,.035);}
[data-testid="stMetricLabel"] {color:#655875;}
[data-testid="stMetricValue"] {color:#3E285B; font-weight:760;}
div.stButton > button[kind="primary"],div.stDownloadButton > button[kind="primary"] {background:#7855B5; border-color:#7855B5; color:white;}
div.stButton > button {border-radius:10px;}
[data-testid="stTabs"] button {font-size: 1rem;}
.title-banner {background:linear-gradient(110deg,#ECE4FA 0%,#F6F0FF 70%,#FFFFFF 100%); border:1px solid #E6DAF5; border-radius:22px; padding:29px 32px; margin:6px 0 23px;}
.title-banner h1 {margin:0; font-size:2.45rem; line-height:1.25; color:#472B72 !important;}
.title-banner p {margin:9px 0 0; font-size:1.07rem; font-weight:500; color:#64527A;}
.label {font-size:.82rem; letter-spacing:.08em; font-weight:800; color:#7452AC; margin-bottom:6px;}
.section-caption {color:#7B7088; font-size:.91rem; margin-top:-5px; margin-bottom:20px;}
.info-strip {background:#F1ECFA; border:1px solid #E2D7F1; padding:17px 20px; border-radius:13px; margin:14px 0 22px; line-height:1.65; color:#47365D;}
.slim-rule {height:1px; background:#EAE3F3; margin:23px 0;}
[data-testid="stDataFrame"] {border:1px solid #E4D9F1; border-radius:12px; overflow:hidden;}
@media (max-width: 700px) {.title-banner {padding:22px 19px;} .title-banner h1{font-size:1.8rem;} .block-container{padding-left:1rem;padding-right:1rem;}}
</style>
""", unsafe_allow_html=True)


# Optional password gate: configure APP_PASSWORD under Streamlit Cloud Secrets.
# Without the secret, local execution remains open for convenient testing.
try:
    _configured_password = st.secrets.get("APP_PASSWORD", "")
except Exception:  # Streamlit may report missing secrets.toml on local devices.
    _configured_password = ""
if _configured_password and not st.session_state.get("authenticated", False):
    st.markdown('<div class="title-banner"><div class="label">PRIVATE ACCESS</div><h1>메뉴인사이트</h1><p>서비스를 이용하려면 비밀번호를 입력해 주세요.</p></div>', unsafe_allow_html=True)
    with st.form("password_form"):
        entered_password = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("입장하기", type="primary")
    if submitted:
        if hmac.compare_digest(entered_password, str(_configured_password)):
            st.session_state["authenticated"] = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")
    st.stop()


@st.cache_data(show_spinner=False)
def train_data() -> pd.DataFrame:
    return load_joined("train.csv")


@st.cache_data(show_spinner=False)
def test_data() -> pd.DataFrame:
    return load_joined("test.csv")


@st.cache_data(show_spinner=False)
def meals_data() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "meal_info.csv")


@st.cache_data(show_spinner=False)
def centers_data() -> pd.DataFrame:
    return pd.read_csv(DATA_DIR / "fulfilment_center_info.csv")


@st.cache_resource(show_spinner=False)
def model_data():
    return joblib.load(MODEL_DIR / "order_model.joblib")


@st.cache_data(show_spinner=False)
def evaluation_data() -> dict:
    return json.loads((MODEL_DIR / "validation_report.json").read_text(encoding="utf-8"))


def style_plot(fig, height=360):
    fig.update_layout(
        template="plotly_white", height=height,
        margin=dict(l=16, r=15, t=24, b=18),
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="white",
        font=dict(color="#413451", size=13),
        title_font_color=DEEP,
        legend_title_text="",
    )
    fig.update_xaxes(showgrid=False, linecolor="#E4DCEE")
    fig.update_yaxes(gridcolor="#EEE8F6", zerolinecolor="#EEE8F6")
    return fig


def section(title: str, desc: str = ""):
    st.subheader(title)
    if desc:
        st.markdown(f'<p class="section-caption">{desc}</p>', unsafe_allow_html=True)


def display_meal(meal_id: int, meal_info: pd.DataFrame) -> str:
    r = meal_info.loc[meal_info.meal_id == meal_id]
    if len(r):
        return f"{int(meal_id)} · {r.iloc[0]['category']} / {r.iloc[0]['cuisine']}"
    return str(meal_id)


def title_banner():
    st.markdown(f"""
    <div class="title-banner">
      <div class="label">WEEKLY FOOD DEMAND FORECAST</div>
      <h1>{APP_TITLE}</h1>
      <p>{APP_SUBTITLE}</p>
    </div>
    """, unsafe_allow_html=True)


# 두 가지 모드는 하나의 웹앱에 있습니다.
# 1) Kaggle: 공개 데이터 + 사전 학습 모델로 체험
# 2) 내 가게: 내 판매 기록을 업로드하고 별도 모델로 재학습
with st.sidebar:
    st.markdown("### 메뉴인사이트")
    mode = st.radio("데이터 사용 방식",
        ["내 가게 데이터 분석", "Kaggle 예시 데이터 체험"],
        index=0, key="service_mode",
        help="내 가게 모드는 판매 파일로 다시 학습합니다. 예시 모드는 공개 데이터를 사용합니다.")
    st.divider()

if mode == "내 가게 데이터 분석":
    from store_ui import render_custom_app
    render_custom_app()
    st.stop()

# Verify that this repository contains all included files before rendering.
missing_files = [p for p in (
    DATA_DIR / "train.csv", DATA_DIR / "test.csv", DATA_DIR / "meal_info.csv",
    DATA_DIR / "fulfilment_center_info.csv", MODEL_DIR / "order_model.joblib",
    MODEL_DIR / "validation_report.json",
) if not p.exists()]
if missing_files:
    st.error("실행에 필요한 데이터 또는 모델 파일이 없습니다. ZIP 전체 폴더 구조를 유지해 GitHub에 업로드해 주세요.")
    st.code("\n".join(str(p.relative_to(Path(__file__).parent)) for p in missing_files))
    st.stop()

train = train_data()
test = test_data()
meals = meals_data()
centers = centers_data()
report = evaluation_data()

with st.sidebar:
    st.caption("Kaggle Food Demand Forecasting 데이터로 체험합니다. 내 가게 분석은 위에서 모드를 변경하세요.")
    page = st.radio("메뉴", [
        "프로젝트 소개", "데이터 탐색", "전처리·변수", "모델 성능 비교",
        "주문량 예측", "주간 준비 계획",
    ], label_visibility="collapsed")
    st.divider()
    st.caption("데이터 출처: Kaggle · Food Demand Forecasting (체험용)")
    st.caption("학습 1–145주 / 미래 입력 146–155주")
    st.caption("※ 데이터의 음식 단위는 주문 수량이며, 식재료 무게를 뜻하지 않습니다.")


title_banner()

if page == "프로젝트 소개":
    section("공개 데이터 체험", "Kaggle의 메뉴·센터 데이터를 활용한 데모입니다. 내 가게 분석은 별도 모드를 이용하세요.")
    st.markdown(
        "음식을 지나치게 많이 준비하면 남는 재고가 발생하고, 너무 적게 준비하면 판매 기회를 놓칠 수 있습니다. "
        "이 앱은 과거 주문 기록과 가격·프로모션 정보를 바탕으로 **주간 메뉴별 주문량을 예측**하고 "
        "운영자가 정한 여유율을 적용하여 **준비 수량을 계산**합니다."
    )
    a, b, c, d = st.columns(4)
    a.metric("과거 주문 기록", f"{len(train):,}건")
    b.metric("음식 메뉴", f"{train.meal_id.nunique()}개")
    c.metric("판매센터", f"{train.center_id.nunique()}곳")
    d.metric("예측 대상", "146–155주")
    st.markdown('<div class="slim-rule"></div>', unsafe_allow_html=True)
    section("웹앱 이용 순서")
    cols = st.columns(4)
    for col, tag, head, body in zip(cols,
        ["01", "02", "03", "04"],
        ["데이터 확인", "전처리 확인", "모델 성능 비교", "예측 및 준비 계획"],
        ["주문량 흐름과 메뉴별 수요 파악", "결합 데이터와 입력 변수 확인", "실제 검증 기간의 오차 지표 비교", "센터·메뉴별 주문량과 권장 준비량 확인"]):
        with col:
            st.markdown(f"**{tag}　{head}**")
            st.caption(body)
    st.markdown('<div class="info-strip"><b>앱의 차별점</b><br>예측 숫자를 보여주는 데서 끝나지 않고, 여유율을 직접 조절해 다음 주 메뉴별 준비 계획표를 만들고 CSV로 내려받을 수 있습니다.</div>', unsafe_allow_html=True)
    section("데이터 출처와 해석 범위")
    st.markdown(
        "Kaggle의 *Food Demand Forecasting* 데이터셋을 사용합니다. "
        "1~145주차는 주문량이 기록된 과거 자료이며, 146~155주차는 가격·프로모션 등 입력 정보만 제공됩니다. "
        "학습과 검증은 과거 데이터 내에서 수행하고, 이후 146~155주차의 수요를 예측합니다. "
        "재료별 소요량·실제 폐기량·판매이익 정보는 포함되지 않아 그 값들을 직접 예측하지는 않습니다."
    )

elif page == "데이터 탐색":
    section("주문 데이터 탐색", "주문량의 규모와 패턴을 확인해 보세요.")
    view = train
    st.info("여기는 Kaggle 예시 데이터 체험 모드입니다. 실제 가게 데이터를 학습하려면 사이드바의 ‘내 가게 데이터 분석’ 모드를 사용하세요.")
    options = ["전체"] + sorted(view.category.dropna().astype(str).unique().tolist())
    a, b = st.columns([2, 2])
    with a:
        cat = st.selectbox("메뉴 분류", options)
    with b:
        wk_min, wk_max = int(view.week.min()), int(view.week.max())
        if wk_min == wk_max:
            period = (wk_min, wk_max)
            st.caption(f"분석 기간: {wk_min}주")
        else:
            period = st.slider("분석 주차", wk_min, wk_max, (wk_min, wk_max))
    subset = view.loc[view.week.between(*period)]
    if cat != "전체":
        subset = subset.loc[subset.category == cat]
    if subset.empty:
        st.warning("선택한 조건의 데이터가 없습니다.")
        st.stop()
    c1, c2, c3 = st.columns(3)
    c1.metric("해당 기간 주문량 합계", f"{int(subset.num_orders.sum()):,}개")
    c2.metric("주문 기록", f"{len(subset):,}건")
    c3.metric("건당 평균 주문량", f"{subset.num_orders.mean():,.1f}개")
    weekly = subset.groupby("week", as_index=False)["num_orders"].sum()
    fig = px.line(weekly, x="week", y="num_orders", markers=True,
                  labels={"week": "주차", "num_orders": "주문량 합계"})
    fig.update_traces(line_color=PRIMARY, marker_color=PRIMARY)
    st.plotly_chart(style_plot(fig), use_container_width=True)
    col1, col2 = st.columns(2)
    with col1:
        category_stats = (subset.groupby("category", as_index=False)["num_orders"]
                          .sum().sort_values("num_orders", ascending=False).head(10))
        fig = px.bar(category_stats, x="num_orders", y="category", orientation="h",
                     labels={"num_orders": "주문량", "category": "음식 분류"})
        fig.update_traces(marker_color=PRIMARY)
        fig.update_layout(yaxis={"categoryorder": "total ascending"})
        st.plotly_chart(style_plot(fig, 340), use_container_width=True)
    with col2:
        promo = subset.groupby("emailer_for_promotion")["num_orders"].mean().reset_index()
        promo["프로모션"] = promo.emailer_for_promotion.map({0:"이메일 프로모션 없음",1:"이메일 프로모션 있음"})
        fig = px.bar(promo, x="프로모션", y="num_orders", labels={"num_orders": "평균 주문량"},
                     color="프로모션", color_discrete_sequence=PALETTE)
        st.plotly_chart(style_plot(fig, 340), use_container_width=True)
    with st.expander("데이터 원본 미리보기"):
        st.dataframe(subset.head(120), use_container_width=True, hide_index=True)
    st.caption("※ 프로모션 유무에 따른 평균 차이는 상관관계이며, 프로모션의 인과적 효과를 뜻하지 않습니다.")

elif page == "전처리·변수":
    section("데이터 전처리와 변수 설계", "세 개의 표를 연결하고 예측에 사용할 입력 항목을 구성했습니다.")
    a, b, c = st.columns(3)
    a.metric("주문 기록 train.csv", f"{len(train):,}행")
    b.metric("메뉴 정보 meal_info.csv", f"{len(meals)}행")
    c.metric("센터 정보 fulfilment_center_info.csv", f"{len(centers)}행")
    st.markdown("**데이터 결합**: 주문 기록의 `meal_id`로 메뉴 정보를, `center_id`로 판매센터 정보를 결합했습니다. 각 주문 행은 1건으로 유지됩니다.")
    raw = pd.read_csv(DATA_DIR / "train.csv")
    info = pd.DataFrame({
        "검사 항목": ["원본 주문 기록", "결합 후 기록", "전체 결측치", "고유 주문 ID", "학습 대상"],
        "결과": [f"{len(raw):,}건", f"{len(train):,}건", f"{int(train.isna().sum().sum()):,}개",
                f"{train.id.nunique():,}개", "num_orders (주문량)"],
    })
    st.dataframe(info, hide_index=True, use_container_width=True)
    section("주요 예측 변수")
    variables = pd.DataFrame([
        ["주차", "week", "해당 주차 및 계절성 표현"],
        ["메뉴·센터", "meal_id / center_id", "주문 장소와 품목 차이"],
        ["가격", "checkout_price / base_price", "판매가격과 기준가격"],
        ["프로모션", "emailer_for_promotion / homepage_featured", "이메일·홈페이지 노출 여부"],
        ["메뉴 속성", "category / cuisine", "음식 분류와 유형"],
        ["센터 속성", "city_code / region_code / center_type / op_area", "판매센터 위치 코드·형태·면적"],
        ["추가 파생 변수", "discount_pct / price_ratio / is_discounted", "가격 할인 및 가격 비율"],
    ], columns=["구분", "변수명", "활용 방식"])
    st.dataframe(variables, hide_index=True, use_container_width=True)
    st.markdown('<div class="info-strip">주문별 고유 식별자 <code>id</code>는 예측 변수에서 제외했습니다. <code>num_orders</code>는 정답(예측 대상)이므로 입력 변수에 포함하지 않습니다. 실제 미래 주문량 정보도 사용하지 않습니다.</div>', unsafe_allow_html=True)
    with st.expander("가공된 입력 변수 8행 보기"):
        st.dataframe(make_features(train.head(8)), hide_index=True, use_container_width=True)

elif page == "모델 성능 비교":
    section("AI 예측 모델 성능 비교", "과거 마지막 10주(136–145주)를 별도로 남겨 예측 오차를 확인했습니다.")
    st.markdown(
        "**평가 방식:** 1~135주차 데이터로 모델을 학습한 뒤 **136~145주차를 검증**했습니다. "
        "미래의 주문량을 학습 과정에서 미리 보지 않도록 시간 순서대로 나눴습니다. "
        "평가 후 실제 예측용 LightGBM은 1~145주차 자료로 다시 학습했습니다."
    )
    metrics = pd.DataFrame(report["methods"])
    rank = metrics.sort_values("WAPE")
    a, b, c = st.columns(3)
    a.metric("검증 데이터", f"{report['validation_rows']:,}건")
    b.metric("운영 모델", report["deployed_model"])
    c.metric("LightGBM 검증 WAPE", f"{metrics.loc[metrics.name == 'LightGBM 회귀', 'WAPE'].iloc[0]:.2f}%")
    st.markdown("**모델별 검증 결과**")
    st.dataframe(metrics.rename(columns={"name":"모델", "train_rows":"학습 데이터(건)",
                    "MAE":"MAE (낮을수록 좋음)","RMSE":"RMSE (낮을수록 좋음)",
                    "WAPE":"WAPE % (낮을수록 좋음)"}), use_container_width=True, hide_index=True)
    fig = px.bar(rank, x="WAPE", y="name", orientation="h", text="WAPE",
                 labels={"WAPE":"가중 절대 백분율 오차(%)", "name":"모델"})
    fig.update_traces(marker_color=PRIMARY, texttemplate="%{text:.1f}%", textposition="outside")
    fig.update_layout(yaxis={"categoryorder":"total descending"})
    st.plotly_chart(style_plot(fig, 350), use_container_width=True)
    st.info("MAE는 평균 절대 오차, RMSE는 큰 오차에 더 민감한 지표, WAPE는 전체 실제 주문량 대비 절대 오차의 비율입니다. 모두 낮을수록 좋습니다.")
    if rank.iloc[0]["name"] != report["deployed_model"]:
        st.warning("검증 WAPE가 가장 낮은 모델과 배포 모델이 다릅니다. 배포 모델은 실행 속도와 재학습 편의성을 고려해 LightGBM으로 정했습니다.")
    st.caption("Random Forest는 실행 시간 절약을 위해 과거 학습 기간에서 추출한 13만 건의 표본을 사용했습니다. 모델별 학습 데이터 규모 차이를 고려해 비교해 주세요.")
    st.caption("※ 146~155주차는 정답 데이터가 없으므로 이 기간의 실제 예측 오차를 계산할 수 없습니다.")

elif page == "주문량 예측":
    section("메뉴별 주문량 예측", "센터와 메뉴를 선택하고 미래 주차의 주문량을 살펴보세요.")
    st.markdown("146~155주차에 제공된 **예정 가격·프로모션 정보**를 이용한 예측입니다.")
    a, b = st.columns(2)
    with a:
        chosen_week = st.selectbox("예측 주차", sorted(test.week.unique()), index=0)
    within_week = test.loc[test.week == chosen_week]
    with b:
        center = st.selectbox("판매센터", sorted(within_week.center_id.unique()),
                              format_func=lambda v: f"센터 {v}")
    rows = within_week.loc[within_week.center_id == center]
    meal_id = st.selectbox("메뉴", sorted(rows.meal_id.unique()),
                           format_func=lambda v: display_meal(v, meals))
    row = rows.loc[rows.meal_id == meal_id].head(1).copy()
    if row.empty:
        st.warning("해당 조건의 예측 자료가 없습니다.")
        st.stop()
    src = row.iloc[0]
    left, middle, right = st.columns([1.2, 1.2, 1])
    with left:
        checkout = st.number_input("예정 판매가격", min_value=0.01, max_value=100_000.0,
                                   value=float(src.checkout_price), step=1.0,
                                   key=f"price_{chosen_week}_{center}_{meal_id}")
    with middle:
        promo = st.toggle("이메일 프로모션", value=bool(src.emailer_for_promotion),
                          key=f"promo_{chosen_week}_{center}_{meal_id}")
        featured = st.toggle("홈페이지 노출", value=bool(src.homepage_featured),
                             key=f"featured_{chosen_week}_{center}_{meal_id}")
    with right:
        buffer = st.slider("준비 여유율 (%)", min_value=0, max_value=50, value=10, step=5)
    row.loc[:, "checkout_price"] = checkout
    row.loc[:, "emailer_for_promotion"] = int(promo)
    row.loc[:, "homepage_featured"] = int(featured)
    predicted = float(predict_counts(model_data(), row)[0])
    planned = ceil(predicted * (1 + buffer / 100))
    st.markdown("#### 예측 결과")
    m1, m2, m3 = st.columns(3)
    m1.metric("AI 예상 주문량", f"{predicted:,.0f}개")
    m2.metric("추천 준비 수량", f"{planned:,}개")
    m3.metric("추가 준비 여유", f"{planned - ceil(predicted):,}개")
    matched = train.loc[(train.center_id == center) & (train.meal_id == meal_id)]
    history = matched.groupby("week", as_index=False)["num_orders"].sum().tail(20)
    if not history.empty:
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=history.week, y=history.num_orders, name="과거 실제 주문량",
                                 mode="lines+markers", line=dict(color=PRIMARY, width=3)))
        fig.add_trace(go.Scatter(x=[chosen_week], y=[predicted], name="선택 주차 AI 예측",
                                 mode="markers", marker=dict(color="#E19D50", size=15, symbol="diamond")))
        fig.update_layout(xaxis_title="주차", yaxis_title="주문 수량(개)")
        st.plotly_chart(style_plot(fig, 360), use_container_width=True)
    st.markdown('<div class="info-strip"><b>운영 시뮬레이션</b><br>추천 준비 수량 = AI 예상 주문량 × (1 + 여유율). 예측 오차가 있을 수 있으며, 여유율은 운영자가 설정하는 가정값입니다. 가격·프로모션 값을 바꿔 보는 기능은 조건별 예측 비교일 뿐, 가격 변경의 인과적 효과를 보장하지 않습니다.</div>', unsafe_allow_html=True)

elif page == "주간 준비 계획":
    section("판매센터 주간 준비 계획", "해당 주차에 판매가 예정된 모든 메뉴의 준비 수량을 한 번에 계산합니다.")
    a, b, c = st.columns(3)
    with a:
        chosen_week = st.selectbox("계획 주차", sorted(test.week.unique()), index=0)
    subset_w = test.loc[test.week == chosen_week]
    with b:
        center = st.selectbox("판매센터", sorted(subset_w.center_id.unique()),
                              format_func=lambda v: f"센터 {v}")
    with c:
        buffer = st.slider("준비 여유율 (%)", 0, 50, 10, step=5)
    selected = subset_w.loc[subset_w.center_id == center].copy()
    if selected.empty:
        st.warning("선택한 센터의 예측 자료가 없습니다.")
        st.stop()
    selected["예상 주문량"] = predict_counts(model_data(), selected)
    selected["추천 준비량"] = np.ceil(selected["예상 주문량"] * (1 + buffer / 100)).astype(int)
    selected["메뉴"] = selected["meal_id"].astype(str) + " · " + selected["category"].fillna("-") + " / " + selected["cuisine"].fillna("-")
    st.markdown("#### 추천 준비 계획 요약")
    m1, m2, m3 = st.columns(3)
    m1.metric("예측 메뉴 수", f"{len(selected)}개")
    m2.metric("주간 예상 주문량 합계", f"{selected['예상 주문량'].sum():,.0f}개")
    m3.metric("권장 준비 수량 합계", f"{selected['추천 준비량'].sum():,}개")
    output = selected[["week", "center_id", "meal_id", "category", "cuisine", "checkout_price",
                       "base_price", "emailer_for_promotion", "homepage_featured", "예상 주문량", "추천 준비량"]].copy()
    output["예상 주문량"] = output["예상 주문량"].round(1)
    output = output.sort_values("예상 주문량", ascending=False)
    st.dataframe(output.rename(columns={"week": "주차", "center_id": "센터", "meal_id": "메뉴 코드",
                                  "category": "분류", "cuisine": "종류", "checkout_price": "예정 판매가",
                                  "base_price": "기준가", "emailer_for_promotion": "이메일 홍보",
                                  "homepage_featured": "메인 노출"}),
                 hide_index=True, use_container_width=True)
    st.download_button("📥 준비 계획표 CSV 다운로드", data=output.to_csv(index=False).encode("utf-8-sig"),
                       file_name=f"weekly_plan_{chosen_week}_center_{center}.csv", mime="text/csv", type="primary")
    display = selected.nlargest(10, "예상 주문량").sort_values("예상 주문량")
    fig = px.bar(display, x="예상 주문량", y="메뉴", orientation="h",
                 labels={"예상 주문량": "예상 주문량(개)"})
    fig.update_traces(marker_color=PRIMARY)
    st.plotly_chart(style_plot(fig, 390), use_container_width=True)
    st.caption("권장 준비량은 예측치와 지정한 여유율로 계산한 계획 수치입니다. 실재고·유통기한·폐기비용·식재료 소요량을 반영한 최적화 결과는 아닙니다.")

st.markdown('<div class="slim-rule"></div>', unsafe_allow_html=True)
st.caption("메뉴인사이트 · Kaggle 예시 모드 | 예측 결과는 교육용 참고 자료입니다.")
