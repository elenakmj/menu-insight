"""메뉴인사이트 — daily store sales analytics & weekly demand forecasting.

One Streamlit app, two separately handled data sources:
- uploaded store data (or an explicitly marked synthetic restaurant sample);
- Kaggle Food Demand Forecasting example data (bundled, pre-trained model).

No analytics are displayed until the user chooses and loads a data source.
"""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
from html import escape
from math import ceil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from forecast_core import DATA_DIR, MODEL_DIR, load_joined, predict_counts
from store_forecast import (
    demo_store_csv, fit_and_predict, guess_column, normalize_sales,
    prepare_weekly, read_uploaded,
)

ROOT = Path(__file__).resolve().parent
APP_NAME = "메뉴인사이트"  # 가제: 제목 변경은 이 변수에서 가능
INK = "#31215D"
PURPLE = "#753FC6"
LILAC = "#AE83E8"
PINK = "#E78BC6"
BLUE = "#93BDF3"
SOFT = "#F7F4FE"
GRAPH = [PURPLE, PINK, BLUE, "#BCA7E8", "#7A88DC"]
PAGES = ["홈", "판매 현황 분석", "메뉴 분석", "AI 수요 예측", "운영 계획", "이용 안내"]

st.set_page_config(page_title=f"{APP_NAME} | AI 판매·수요 분석", page_icon="📊", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
:root { color-scheme: light; }
[data-testid="stAppViewContainer"] { background: #FDFBFF; color: #332750; }
[data-testid="stSidebar"] { background: linear-gradient(180deg,#F8F4FF 0%,#F3EEFD 100%); border-right: 1px solid #E8DFF8; }
[data-testid="stSidebar"] .stRadio > label { font-weight: 700; color:#59447A !important; }
[data-testid="stHeader"] { background: transparent; }
.block-container { max-width: 1370px; padding-top: 1.15rem; padding-bottom: 3.5rem; }
h1,h2,h3,h4 { color:#392266 !important; letter-spacing:-.034em; }
[data-testid="stMarkdownContainer"] p, .stMarkdown p { color:#4B3B65; }
[data-testid="stMetric"] { background:white; padding:18px; border:1px solid #E8DDFB; border-radius:20px; box-shadow:0 5px 17px rgba(104,73,160,.045); }
[data-testid="stMetricLabel"] { color:#6E5E81; }
[data-testid="stMetricValue"] { font-weight:800; color:#3E2674; }
[data-testid="stDataFrame"] { border:1px solid #E4D9F7; border-radius:13px; overflow:hidden; }
[data-testid="stFileUploader"] { background:#FCFAFF; border-radius:16px; }
div.stButton > button { border-radius:12px; border-color:#D8C7EF; font-weight:750; min-height:2.65rem; }
div.stButton > button[kind="primary"],div.stFormSubmitButton > button[kind="primary"],div.stDownloadButton > button[kind="primary"] { background:#753FC6 !important; color:white !important; border-color:#753FC6 !important; box-shadow: 0 6px 13px rgba(114,67,188,.17); }
div.stButton > button[kind="primary"]:hover,div.stFormSubmitButton > button[kind="primary"]:hover { background:#6232AE !important; }
[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) { background: #E9DDFB; border-radius:9px; }
.hero { display:flex; align-items:center; justify-content:space-between; min-height:199px; padding:23px 32px;
 background:linear-gradient(108deg,#FFFFFF 4%,#F9F5FF 49%,#EBE1FB 100%);
 border:1px solid #E8DFFA; border-radius:25px; margin: 8px 0 23px; overflow:hidden; position:relative; }
.hero::after { content:"";position:absolute; right:0;top:0;bottom:0;width:45%; background:linear-gradient(136deg,transparent,#D9C6F8AA); border-radius:50% 0 0 60%;pointer-events:none; }
.hero-copy { position:relative;z-index:2; flex:1 1 62%; }
.hero-kicker { display:inline-block; font-weight:800; font-size:.81rem;letter-spacing:.06em; padding:6px 13px;
 background:#EFE4FD;color:#6E3FB2; border-radius:99px; margin-bottom:12px; }
.hero h1 { font-size:clamp(2.0rem,3.6vw,2.85rem);line-height:1.2;margin:0; color:#3F2374 !important; }
.hero p { font-size:1.03rem; color:#68517F; line-height:1.6; margin:12px 0 0; font-weight:560; }
.hero-img { display:block; position:absolute;z-index:1; width:34%; max-width:385px; right:7px; bottom:-10px; object-fit:contain; }
.side-brand { padding:17px 7px 15px; }
.side-brand strong { font-size:1.55rem; font-weight:900; color:#3C226C; letter-spacing:-.06em; }
.side-brand small { display:block; margin-top:3px;color:#8061B0; font-size:.78rem; }
.section-title { margin:10px 0 14px; font-size:1.37rem; font-weight:850; color:#3E286F; letter-spacing:-.03em; }
.section-caption { margin:-8px 0 18px; color:#796B8E; font-size:.93rem; }
.feature { background:#FFFFFF;border:1px solid #E6DBF5;border-radius:19px;padding:21px 23px;box-shadow:0 5px 20px rgba(100,65,145,.035); margin-bottom:13px; }
.feature.pink { background:linear-gradient(110deg,#FFF7FC,#FCEFF9);border-color:#F1DCEC; }
.feature.blue { background:linear-gradient(110deg,#F5F9FF,#EDF5FF);border-color:#DAE8FB; }
.feature.purple { background:linear-gradient(110deg,#FBF8FF,#F0E7FF); }
.feature-title {font-size:1.09rem;font-weight:830;color:#4A2F79;margin:0 0 6px;}
.feature-body {font-size:.92rem;color:#68587C;line-height:1.65;margin:0;}
.notice {padding:14px 18px;border-radius:14px;background:#EDF5FF;border:1px solid #D8E8FB;color:#4A6085;line-height:1.7;margin:15px 0;}
.kpi {background:#FFFFFF;border:1px solid #E7DDF7;border-radius:18px;padding:17px 19px;min-height:114px;box-shadow:0 5px 17px rgba(84,54,144,.04);}
.kpi span {color:#6B5D83; font-weight:720;font-size:.86rem;}
.kpi strong {display:block;font-weight:850;font-size:1.58rem; letter-spacing:-.05em;color:#3B256B;margin-top:8px;white-space:nowrap;}
.kpi.pink {background:#FFF5FB;border-color:#F4E0F0;}.kpi.blue {background:#F2F7FE;border-color:#DEEAFA;}.kpi.purple {background:#F8F2FF;}
.eyebrow { font-size:.79rem; color:#8A65C0; font-weight:850;letter-spacing:.075em; }
.stDivider { border-color:#ECE5F7; }
[data-testid="stAlert"] {border-radius:13px;}
@media (max-width: 700px) {.block-container{padding-left:1rem;padding-right:1rem;}.hero{padding:19px; min-height:160px;}.hero-img{opacity:.20;width:65%;right:-20px;}.hero-copy{flex-basis:100%;}.hero h1{font-size:1.8rem;}.hero p{font-size:.86rem;}.kpi strong{font-size:1.2rem;} }
</style>
""", unsafe_allow_html=True)

# Password is configured ONLY in Streamlit Cloud Secrets, not in a public GitHub file.
try:
    password = str(st.secrets.get("APP_PASSWORD", ""))
except Exception:
    password = ""
if password and not st.session_state.get("authorized", False):
    st.markdown('<div class="hero"><div class="hero-copy"><span class="hero-kicker">WELCOME</span><h1>메뉴인사이트</h1><p>판매 데이터 분석 및 AI 수요 예측</p></div></div>',unsafe_allow_html=True)
    with st.form("access"):
        typed = st.text_input("비밀번호를 입력해 주세요",type="password")
        login = st.form_submit_button("입장하기",type="primary")
    if login:
        if hmac.compare_digest(typed, password):
            st.session_state["authorized"] = True
            st.rerun()
        else:
            st.error("비밀번호가 올바르지 않습니다.")
    st.stop()


def safe(s) -> str:
    return escape(str(s))


def image_data() -> str:
    file = ROOT / "assets" / "restaurant_growth.webp"
    if file.exists():
        return "data:image/webp;base64,"+base64.b64encode(file.read_bytes()).decode("ascii")
    return ""


def hero():
    pic = image_data()
    img = f'<img class="hero-img" alt="음식점과 수요 분석 그래프 일러스트" src="{pic}" />' if pic else ""
    st.markdown(f'''<div class="hero"><div class="hero-copy"><span class="hero-kicker">AI FOOD ANALYTICS</span>
    <h1>메뉴인사이트</h1><p>음식점 판매 현황 분석부터 다음 주 메뉴별 수요 예측까지</p></div>{img}</div>''',unsafe_allow_html=True)


def heading(title, desc=""):
    st.markdown(f'<div class="section-title">{safe(title)}</div>',unsafe_allow_html=True)
    if desc:
        st.markdown(f'<div class="section-caption">{safe(desc)}</div>',unsafe_allow_html=True)


def feature(title, body, tone="purple"):
    st.markdown(f'<div class="feature {tone}"><div class="feature-title">{safe(title)}</div><p class="feature-body">{safe(body)}</p></div>',unsafe_allow_html=True)


def metrics(items):
    cols = st.columns(len(items))
    for idx,(title,value) in enumerate(items):
        tone = ("purple","pink","blue","purple")[idx%4]
        cols[idx].markdown(f'<div class="kpi {tone}"><span>{safe(title)}</span><strong>{safe(value)}</strong></div>',unsafe_allow_html=True)


def chart_style(fig, height=335):
    fig.update_layout(template="plotly_white",height=height,margin=dict(l=10,r=10,t=18,b=13),
                      paper_bgcolor="rgba(0,0,0,0)",plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Arial, sans-serif",size=12,color=INK),legend_title_text="",
                      hoverlabel=dict(bgcolor="white",font_color=INK))
    fig.update_xaxes(showgrid=False,showline=False,zeroline=False)
    fig.update_yaxes(gridcolor="#EAE2F5",zeroline=False)
    return fig


def chart_card(title, fig, height=335):
    with st.container(border=True):
        st.markdown(f'**{title}**')
        st.plotly_chart(chart_style(fig,height),use_container_width=True,config={"displayModeBar":False})


def go_to(page: str):
    st.session_state["pending_page"] = page
    st.rerun()


def source_changed():
    st.session_state["selected_page"] = "홈"


# --- Sidebar and navigation ---
if "pending_page" in st.session_state:
    st.session_state["selected_page"] = st.session_state.pop("pending_page")
if "selected_page" not in st.session_state:
    st.session_state["selected_page"] = "홈"

with st.sidebar:
    st.markdown('<div class="side-brand"><strong>◫ 메뉴인사이트</strong><small>Menu Insight · AI Food Analytics</small></div>',unsafe_allow_html=True)
    source = st.radio("데이터 선택",["매장 데이터", "Kaggle 예시 데이터"],key="source_select",on_change=source_changed)
    st.divider()
    page = st.radio("메뉴",PAGES,key="selected_page",label_visibility="collapsed")
    st.divider()
    st.caption("판매 데이터 분석 · 다음 주 수요 예측")
    st.caption("과제 체험용 분석 도구 | 비밀번호는 Streamlit Secrets에서 설정")

hero()
active = st.session_state.get("active_source")
source_id = "store" if source == "매장 데이터" else "kaggle"
ready = active == source_id and (source_id == "kaggle" or st.session_state.get("store_analysis") is not None)

@st.cache_data(show_spinner=False)
def kaggle_summary():
    df = load_joined("train.csv")
    weekly = df.assign(estimated_value=df["num_orders"].astype(float)*df["checkout_price"].astype(float)).groupby("week",as_index=False).agg(
        quantity=("num_orders","sum"),order_value=("estimated_value","sum"))
    bymeal = df.groupby(["meal_id","category","cuisine"],dropna=False,as_index=False).agg(
        quantity=("num_orders","sum"))
    return {"weekly":weekly, "menu":bymeal, "rows":len(df),"centers":df.center_id.nunique(),
            "meals":df.meal_id.nunique(), "volume":float(df.num_orders.sum()), "value":float(weekly.order_value.sum())}

@st.cache_data(show_spinner=False)
def kaggle_future():
    return load_joined("test.csv")

@st.cache_resource(show_spinner=False)
def kaggle_model():
    return joblib.load(MODEL_DIR / "order_model.joblib")

@st.cache_data(show_spinner=False)
def kaggle_validation():
    return json.loads((MODEL_DIR / "validation_report.json").read_text(encoding="utf-8"))


def money(n):
    return f"{float(n):,.0f}원"


def choose_store(sales: pd.DataFrame, key: str):
    stores = sorted(sales["store"].astype(str).unique().tolist())
    if len(stores)>1:
        v=st.selectbox("매장 선택",["전체 매장"]+stores,key=key)
        if v!="전체 매장":
            return sales.loc[sales["store"]==v].copy(),v
    return sales,"전체 매장"


def has_money(sales):
    return sales["revenue"].notna().any()


def store_sales_page(sales: pd.DataFrame):
    heading("판매 현황 분석","업로드한 기록을 바탕으로 실제 판매량과 매출 흐름을 분석합니다.")
    x,_=choose_store(sales,"sales_store")
    covered = float(x.revenue.notna().mean())
    revenue_ok=has_money(x)
    avg_day=(x.groupby("date")["revenue"].sum(min_count=1).mean() if revenue_ok else np.nan)
    metrics([("총 매출액" if revenue_ok else "총 판매수량",money(x.revenue.sum()) if revenue_ok else f"{x.quantity.sum():,.0f}개"),
            ("판매 기록",f"{len(x):,}행"),("메뉴 수",f"{x.menu.nunique():,}개"),
            ("일평균 매출" if revenue_ok else "기록된 일수",money(avg_day) if revenue_ok else f"{x.date.nunique()}일")])
    if 0<covered<1:
        st.warning("금액 열이 일부 행에만 있어 매출액은 금액이 입력된 기록만 합산했습니다.")
    if not revenue_ok:
        st.info("판매단가 또는 매출액 열이 없어 금액 대신 판매수량을 표시합니다. 매출 분석을 보려면 해당 열을 포함해 다시 업로드해 주세요.")
    st.write("")
    metric_col="revenue" if revenue_ok else "quantity"
    label="매출액" if revenue_ok else "판매수량"
    perweek = x.assign(week_start=x["date"].dt.to_period("W-SUN").dt.start_time).groupby("week_start",as_index=False)[metric_col].sum()
    f1=go.Figure()
    f1.add_trace(go.Scatter(x=perweek["week_start"],y=perweek[metric_col],mode="lines+markers",name=label,
                            line=dict(color=PURPLE,width=3),marker=dict(color=PURPLE,size=7),fill="tozeroy",fillcolor="rgba(173,132,231,.12)"))
    f1.update_layout(yaxis_title=f"{label} ({'원' if revenue_ok else '개'})",xaxis_title="주간 시작일")
    bydate=x.groupby("date",as_index=False)[metric_col].sum()
    bydate["weekday"]=bydate["date"].dt.dayofweek
    byweekday=bydate.groupby("weekday",as_index=False)[metric_col].mean()
    byweekday["요일"]=byweekday["weekday"].map(dict(enumerate(list("월화수목금토일"))))
    f2=px.bar(byweekday,x="요일",y=metric_col,category_orders={"요일":list("월화수목금토일")})
    f2.update_traces(marker_color=[BLUE,BLUE,BLUE,BLUE,LILAC,PINK,PINK],marker_line_width=0)
    f2.update_layout(xaxis_title="",yaxis_title=f"평균 {label} ({'원' if revenue_ok else '개'})")
    top=x.groupby("menu",as_index=False)["quantity"].sum().nlargest(5,"quantity").sort_values("quantity")
    f3=px.bar(top,x="quantity",y="menu",orientation="h",text="quantity")
    f3.update_traces(marker_color=["#C6A7EB","#BDA2E8","#A98CE4","#9465D9",PURPLE],texttemplate="%{text:,.0f}",textposition="outside")
    f3.update_layout(xaxis_title="판매 수량 (개)",yaxis_title="",xaxis_range=[0,float(top.quantity.max())*1.22])
    a,b=st.columns([1.05,1])
    with a:chart_card("주간 매출 추이" if revenue_ok else "주간 판매량 추이",f1)
    with b:chart_card("요일별 평균 매출" if revenue_ok else "요일별 평균 판매량",f2)
    chart_card("메뉴별 판매 순위 TOP 5",f3,300)
    st.caption("요일별 평균은 판매 기록이 존재하는 날짜의 일별 합계를 기준으로 계산합니다. 휴무일·기록 누락일은 0원으로 가정하지 않습니다.")


def store_menu_page(sales):
    heading("메뉴 분석","메뉴별 판매수량·매출 기여도를 확인합니다.")
    x,_=choose_store(sales,"menu_store")
    agg=x.groupby("menu",as_index=False).agg(판매수량=("quantity","sum"),매출액=("revenue",lambda s:s.sum(min_count=1)))
    agg=agg.sort_values("판매수량",ascending=False)
    agg["판매량 비중 (%)"]=(100*agg.판매수량/max(agg.판매수량.sum(),1)).round(1)
    c1,c2=st.columns([1.05,.95])
    top=agg.head(5).sort_values("판매수량")
    bar=px.bar(top,x="판매수량",y="menu",orientation="h",text="판매수량")
    bar.update_traces(marker_color=[BLUE,"#BFA8E8",LILAC,PINK,PURPLE],texttemplate="%{text:,.0f}",textposition="outside")
    bar.update_layout(xaxis_title="수량 (개)",yaxis_title="",xaxis_range=[0,float(top.판매수량.max())*1.22])
    with c1:chart_card("판매량 상위 5개 메뉴",bar)
    pie=px.pie(agg.head(7),names="menu",values="판매수량",hole=.68,color_discrete_sequence=GRAPH)
    pie.update_traces(textposition="inside",textinfo="percent")
    with c2:chart_card("메뉴별 판매 비중",pie)
    st.markdown("#### 메뉴별 상세 현황")
    if not has_money(x):
        agg=agg.drop(columns="매출액")
        st.info("판매단가 또는 매출액 데이터가 없어서 매출액은 표시하지 않습니다.")
    st.dataframe(agg.rename(columns={"menu":"메뉴"}),hide_index=True,use_container_width=True)


def store_forecast_page(payload):
    heading("AI 수요 예측","매장 판매 기록으로 학습한 결과를 바탕으로 다음 1주의 메뉴별 판매량을 추정합니다.")
    report=payload["result"]
    if report["metrics"]:
        val=pd.DataFrame(report["metrics"])
        st.markdown("#### 예측 방법별 검증 성능")
        st.dataframe(val.style.format({"MAE":"{:.1f}","WAPE (%)":"{:.1f}%"}),hide_index=True,use_container_width=True)
        st.info(f"검증 기간: 최근 {report['validation_weeks']}주 | 선택된 방식: **{report['model']}**. MAE가 낮을수록 정확합니다.")
        if report.get("note"):st.caption(report["note"])
    else:
        st.warning("기록이 충분하지 않아 AI 모델의 성능을 검증하지 못했습니다. 현재는 최근 4주 평균을 이용한 기준 예측입니다. 16주 이상의 기록을 권장합니다.")
    st.caption("미래 데이터를 학습에 사용하지 않도록 시간순으로 분리해 검증합니다. 실매장 성과를 보장하지 않습니다.")
    fut=report["forecast"]
    x,y=st.columns(2)
    with x:store=st.selectbox("매장",sorted(fut.store.unique()),key="forecast_store")
    with y:menu=st.selectbox("메뉴",sorted(fut.loc[fut.store==store,"menu"].unique()),key="forecast_menu")
    row=fut.loc[(fut.store==store)&(fut.menu==menu)].iloc[0]
    match=payload["weekly"].loc[(payload["weekly"].store==store)&(payload["weekly"].menu==menu)].tail(16)
    metrics([("다음 주 예상 판매량",f"{float(row.predicted):,.0f}개"),("예측 방법",row.prediction_method),("기록 주수",f"{int(row.num_weeks)}주")])
    st.write("")
    fig=go.Figure()
    fig.add_trace(go.Scatter(x=match.week_start,y=match.quantity,mode="lines+markers",name="과거 판매",line=dict(color=PURPLE,width=3)))
    fig.add_trace(go.Scatter(x=[row.week_start],y=[row.predicted],mode="markers",name="다음 주 예측",marker=dict(color=PINK,size=13,symbol="diamond")))
    fig.update_layout(xaxis_title="주간 시작일",yaxis_title="판매량 (개)")
    chart_card(f"{menu} · 실제 판매량과 다음 주 예측",fig,350)
    st.caption("예측 수치는 참고용이며, 날씨·휴무·행사·영업시간 등 학습되지 않은 조건에 따라 오차가 커질 수 있습니다.")


def store_plan_page(payload):
    heading("운영 계획","예상 판매량과 여유율을 바탕으로 다음 주 준비 수량을 계산합니다.")
    forecast=payload["result"]["forecast"]
    left,right=st.columns([1.1,1])
    with left:chosen=st.selectbox("매장",sorted(forecast.store.unique()),key="plan_store")
    with right:margin=st.slider("준비 여유율 (%)",0,50,10,5,key="plan_buffer")
    f=forecast.loc[forecast.store==chosen].copy()
    f["추천 준비 수량"] = np.ceil(f.predicted*(1+margin/100)).astype(int)
    f["예상 판매량"] = f.predicted.round(1)
    f["메뉴"] = f.menu
    out=f[["메뉴","예상 판매량","추천 준비 수량","prediction_method"]].rename(columns={"prediction_method":"예측 방법"})
    prices=payload["sales"].loc[payload["sales"].store==chosen].groupby("menu")["unit_price"].median()
    out["참고 판매단가"] = out["메뉴"].map(prices)
    out["예상 매출액(참고)"]=(out["예상 판매량"]*out["참고 판매단가"]).round(0)
    out=out.sort_values("예상 판매량",ascending=False)
    metrics([("예측 메뉴",f"{len(out)}개"),("예상 판매량 합계",f"{f.predicted.sum():,.0f}개"),("추천 준비 수량 합계",f"{out['추천 준비 수량'].sum():,}개")])
    st.write("")
    st.dataframe(out,hide_index=True,use_container_width=True)
    st.download_button("준비 계획표 CSV 다운로드",data=out.to_csv(index=False).encode("utf-8-sig"),file_name="menuinsight_weekly_plan.csv",mime="text/csv",type="primary")
    st.info("추천 준비 수량은 예측 판매량에 설정한 여유율을 적용한 값이며, AI가 계산한 최적 재고량은 아닙니다. 참고 예상 매출액은 최근 판매단가가 유지된다는 가정입니다.")


def kaggle_sales_page(summary):
    heading("공개 데이터 판매 현황","Kaggle 원본의 주간 주문량과 주문액 추정치를 표시합니다.")
    metrics([("주문 기록",f"{summary['rows']:,}행"),("주문 수량 합계",f"{summary['volume']:,.0f}개"),
             ("판매센터",f"{summary['centers']}곳"),("메뉴 종류",f"{summary['meals']}개")])
    st.write("")
    wk=summary["weekly"]
    f=px.line(wk,x="week",y="order_value",markers=True)
    f.update_traces(line_color=PURPLE,line_width=3,marker_color=PURPLE)
    f.update_layout(xaxis_title="데이터 주차",yaxis_title="가격 × 주문수량 (원본 가격 단위)")
    chart_card("주간 주문액 추정 추이",f)
    st.info("Kaggle 데이터에는 날짜 대신 주차 정보만 있으므로 **요일별 평균 매출은 계산할 수 없습니다.** 또한 주문액 추정치는 주문수량 × 주문가격이며 실제 결제 매출액과 다를 수 있습니다.")
    items=summary["menu"].nlargest(5,"quantity").copy()
    items["display"] = items.apply(lambda r:f"메뉴 {int(r.meal_id)} · {r.category}",axis=1)
    f2=px.bar(items.sort_values("quantity"),x="quantity",y="display",orientation="h",text="quantity")
    f2.update_traces(marker_color=PURPLE,texttemplate="%{text:,.0f}",textposition="outside")
    f2.update_layout(xaxis_title="주문 수량 (개)",yaxis_title="",xaxis_range=[0,float(items.quantity.max())*1.2])
    chart_card("메뉴별 주문량 TOP 5",f2,310)


def kaggle_menu_page(summary):
    heading("메뉴 분석","원본에는 실제 음식명이 아닌 메뉴 코드·분류만 제공됩니다.")
    items=summary["menu"].copy().sort_values("quantity",ascending=False)
    items["메뉴"] = items.apply(lambda r: f"{int(r.meal_id)} · {r.category} / {r.cuisine}",axis=1)
    items["점유율 (%)"] = (items.quantity/max(items.quantity.sum(),1)*100).round(2)
    st.dataframe(items[["메뉴","quantity","점유율 (%)"]].rename(columns={"quantity":"총 주문수량"}),hide_index=True,use_container_width=True)


def kaggle_predict_page(summary):
    heading("AI 수요 예측","사전 학습된 LightGBM 모델로 Kaggle의 향후 주간 주문량을 예측합니다.")
    report=kaggle_validation()
    st.dataframe(pd.DataFrame(report["methods"])[["name","MAE","RMSE","WAPE"]].rename(columns={"name":"모델","WAPE":"WAPE (%)"}),hide_index=True,use_container_width=True)
    st.caption("검증: 136~145주차, 테스트 데이터 146~155주차는 실제 주문수량이 공개되지 않아 실제 오차 확인이 불가능합니다.")
    test=kaggle_future()
    a,b,c=st.columns(3)
    with a:w=st.selectbox("예측 주차",sorted(test.week.unique()),key="k_week")
    t=test.loc[test.week==w]
    with b:center=st.selectbox("센터",sorted(t.center_id.unique()),key="k_center")
    t=t.loc[t.center_id==center]
    with c:meal=st.selectbox("메뉴 코드",sorted(t.meal_id.unique()),key="k_meal")
    row=t.loc[t.meal_id==meal].head(1).copy()
    predicted=float(predict_counts(kaggle_model(),row)[0])
    metrics([("예상 주문량",f"{predicted:,.0f}개"),("예측 주차",f"{w}주"),("사용 모델","LightGBM")])
    st.caption("메뉴 코드는 Kaggle 제공 식별값이며, 특정 국내 음식점의 판매량을 예측하는 결과가 아닙니다.")


def kaggle_plan_page():
    heading("운영 계획","Kaggle 센터별 예측 주문량에 여유율을 적용한 교육용 계획입니다.")
    data=kaggle_future()
    a,b,c=st.columns(3)
    with a:w=st.selectbox("주차",sorted(data.week.unique()),key="kp_week")
    subset=data.loc[data.week==w]
    with b:center=st.selectbox("센터",sorted(subset.center_id.unique()),key="kp_center")
    with c:buffer=st.slider("여유율 (%)",0,50,10,5,key="kp_buffer")
    plan=subset.loc[subset.center_id==center].copy()
    plan["예상 주문량"] = predict_counts(kaggle_model(),plan)
    plan["추천 준비 수량"] = np.ceil(plan["예상 주문량"]*(1+buffer/100)).astype(int)
    table=plan[["meal_id","category","cuisine","예상 주문량","추천 준비 수량"]].rename(columns={"meal_id":"메뉴 코드","category":"분류","cuisine":"음식 유형"})
    table["예상 주문량"] = table["예상 주문량"].round(1)
    st.dataframe(table.sort_values("예상 주문량",ascending=False),hide_index=True,use_container_width=True)
    st.download_button("Kaggle 주간 준비 계획 CSV",table.to_csv(index=False).encode("utf-8-sig"),file_name="kaggle_weekly_plan.csv",mime="text/csv")
    st.caption("추천 준비 수량은 사용자가 설정한 여유율을 반영한 단순 계산값이며, 재고 최적화 결과가 아닙니다.")


def guide():
    heading("이용 안내","판매 데이터 업로드부터 AI 예측까지")
    feature("① 데이터 선택", "매장 판매 기록을 업로드하거나 Kaggle 공개 데이터로 체험할 수 있습니다.","blue")
    feature("② 매출 분석", "매장 데이터의 날짜·메뉴·판매수량을 분석하며 판매단가 또는 매출액이 있으면 매출 그래프도 제공합니다.","pink")
    feature("③ 수요 예측", "과거 주간 판매 기록을 이용해 다음 1주의 판매량을 예측합니다. 충분한 기록이 있을 때 AI와 단순 평균을 비교합니다.")
    feature("④ 준비 계획", "예측 판매수량에 설정한 여유율을 곱해 계획표를 만들어 내려받습니다.","blue")
    st.markdown("#### 판매 데이터 예시")
    st.dataframe(pd.DataFrame({"날짜":["2026-10-01","2026-10-01","2026-10-02"],"메뉴명":["김치볶음밥","돈가스","김치볶음밥"],"판매수량":[20,16,23],"판매단가":[9500,11000,9500],"매장명":["1호점"]*3}),hide_index=True,use_container_width=True)
    st.info("일별 데이터에 가격·매출 정보가 있으면 요일별 평균 매출을 표시합니다. Kaggle은 주차 데이터라 요일 분석을 제공하지 않습니다.")


def home_upload():
    heading("판매 데이터 불러오기","데이터를 불러온 뒤에만 매출 그래프와 예측 결과가 나타납니다.")
    left,right=st.columns([1.1,.9])
    if source_id=="kaggle":
        with left:feature("Kaggle 공개 데이터로 체험", "Food Demand Forecasting 공개 데이터를 불러와 센터·메뉴별 주문량을 분석합니다.","blue")
        with right:feature("주의", "원본은 주차별 데이터이며 요일별 매출을 분석하거나 실제 개별 음식점에 그대로 적용할 수 없습니다.","pink")
        if st.button("예시 데이터 불러오기",type="primary",use_container_width=True):
            missing=[p for p in [DATA_DIR/"train.csv",DATA_DIR/"test.csv",DATA_DIR/"meal_info.csv",DATA_DIR/"fulfilment_center_info.csv",MODEL_DIR/"order_model.joblib",MODEL_DIR/"validation_report.json"] if not p.exists()]
            if missing:
                st.error("Kaggle 데이터·모델 파일이 누락되어 있습니다: "+", ".join(p.name for p in missing))
            else:
                with st.spinner("Kaggle 원본을 불러오고 있습니다..."): kaggle_summary()
                st.session_state["active_source"]="kaggle"
                go_to("판매 현황 분석")
        return
    with left:
        feature("매장 판매 기록 업로드","날짜·메뉴·판매수량·판매단가를 포함한 CSV 또는 엑셀 파일로 직접 분석합니다.","blue")
    with right:
        feature("예시 데이터로 미리 체험","실제 판매 기록이 없다면 가상의 음식점 판매 데이터를 이용할 수 있습니다.","pink")
    mode=st.radio("데이터 준비 방식",["판매 파일 업로드","가상 음식점 데이터 체험"],horizontal=True,key="store_input_mode")
    sample=demo_store_csv()
    if mode=="판매 파일 업로드":
        col1,col2=st.columns([1.25,.75])
        with col1: file=st.file_uploader("판매 기록 파일 (CSV / XLSX)",type=["csv","xlsx"],key="store_file",help="파일당 18MB 이하, 한 행은 날짜별 메뉴 판매기록")
        with col2: st.download_button("업로드 형식 예시 다운로드",sample,file_name="판매기록_예시.csv",mime="text/csv",use_container_width=True)
        if file is None:
            st.markdown('<div class="notice">판매 데이터를 업로드해 주세요. 실제 데이터가 없다면 <b>가상 음식점 데이터 체험</b>을 선택해 볼 수 있습니다.</div>',unsafe_allow_html=True)
            return
        content,name=file.getvalue(),file.name
    else:
        st.info("가상의 음식점 판매 기록입니다. 매출·AI 예측을 시연하기 위한 합성 데이터이며 실제 업체 기록이 아닙니다.")
        st.download_button("가상 음식점 CSV 다운로드",sample,file_name="가상음식점_샘플.csv",mime="text/csv")
        content,name=sample,"가상음식점_샘플.csv"
    digest=hashlib.sha256(content+name.encode()).hexdigest()
    try:raw=read_uploaded(content,name)
    except Exception as exc:
        st.error(f"파일 확인 실패: {exc}")
        return
    if raw.empty:
        st.error("파일에 데이터가 없습니다.")
        return
    heading("데이터 열 연결","자동으로 찾은 열이 올바른지 확인하세요. 판매단가 또는 매출액이 있어야 매출 그래프를 그릴 수 있습니다.")
    cols=list(raw.columns)
    options=["(선택 안 함)"]+cols
    guessed={k:guess_column(cols,k) for k in ["date","menu","quantity","price","revenue","store"]}
    with st.form("mapping_"+digest[:15]):
        a,b,c=st.columns(3)
        def choose(where,label,k):
            with where:
                default=guessed[k]
                return st.selectbox(label,options,index=options.index(default) if default is not None else 0)
        date=choose(a,"날짜 열 *","date")
        menu=choose(b,"메뉴 열 *","menu")
        qty=choose(c,"판매수량 열 *","quantity")
        d,e,f=st.columns(3)
        price=choose(d,"판매단가 열","price")
        revenue=choose(e,"매출액 열","revenue")
        store=choose(f,"매장명 열","store")
        drop=st.checkbox("마지막 주가 아직 완료되지 않았다면 예측 학습에서 제외",value=False)
        submitted=st.form_submit_button("분석 시작하기",type="primary",use_container_width=True)
    with st.expander("업로드 데이터 미리보기"):
        st.dataframe(raw.head(10),hide_index=True,use_container_width=True)
    if not submitted:return
    mapping={k:(None if v=="(선택 안 함)" else v) for k,v in {"date":date,"menu":menu,"quantity":qty,"price":price,"revenue":revenue,"store":store}.items()}
    try:
        with st.spinner("판매 내역을 정리하고 예측 모델을 검증하는 중입니다..."):
            sales,prep=normalize_sales(raw,mapping)
            if sales["date"].nunique()<14:
                st.warning("날짜 기록이 많지 않습니다. 장기간의 판매 자료를 사용해야 수요 예측이 안정적입니다.")
            weekly,weekinfo=prepare_weekly(sales,drop)
            if weekly.group.nunique()>180 or len(weekly)>28000:
                raise ValueError("매장·메뉴 조합 또는 주간 행이 너무 많습니다. 분석 대상을 줄여 업로드해 주세요.")
            model_out=fit_and_predict(weekly)
    except Exception as exc:
        st.error(f"분석을 완료하지 못했어요: {exc}")
        return
    st.session_state["store_analysis"]={"sales":sales,"weekly":weekly,"result":model_out,
                                         "prep":prep,"weekinfo":weekinfo,"digest":digest,"sample":mode!="판매 파일 업로드"}
    st.session_state["active_source"]="store"
    go_to("판매 현황 분석")


if page=="이용 안내":
    guide()
elif page=="홈" or not ready:
    if page!="홈" and not ready:
        st.info("먼저 홈에서 판매 파일을 업로드하거나 예시 데이터를 불러와 주세요. 데이터를 분석하기 전에는 그래프가 표시되지 않습니다.")
    home_upload()
    if ready:
        st.divider()
        heading("분석 데이터 준비 완료","왼쪽 메뉴에서 판매 현황·수요 예측·운영 계획을 확인하세요.")
        a,b=st.columns(2)
        with a:
            if st.button("판매 현황 보기",use_container_width=True):go_to("판매 현황 분석")
        with b:
            if st.button("AI 수요 예측 보기",use_container_width=True):go_to("AI 수요 예측")
elif source_id=="store":
    payload=st.session_state["store_analysis"]
    sales=payload["sales"]
    if payload["sample"]:
        st.caption("현재 화면은 실제 업체가 아닌 가상의 음식점 판매 데이터를 사용합니다.")
    if page=="판매 현황 분석":store_sales_page(sales)
    elif page=="메뉴 분석":store_menu_page(sales)
    elif page=="AI 수요 예측":store_forecast_page(payload)
    elif page=="운영 계획":store_plan_page(payload)
else:
    summary=kaggle_summary()
    st.caption("Kaggle Food Demand Forecasting · 공개된 과거 주간 주문 데이터 체험")
    if page=="판매 현황 분석":kaggle_sales_page(summary)
    elif page=="메뉴 분석":kaggle_menu_page(summary)
    elif page=="AI 수요 예측":kaggle_predict_page(summary)
    elif page=="운영 계획":kaggle_plan_page()

st.markdown("<div style='height:20px'></div>",unsafe_allow_html=True)
st.caption("메뉴인사이트 | 공개 데이터와 가상 데이터 체험 결과는 교육용 참고 정보입니다. 예측에는 불확실성이 있습니다.")
