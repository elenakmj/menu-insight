"""메뉴인사이트 — 음식점 판매 분석 및 다음 날 수요 예측.

Run: streamlit run app.py
Kaggle reference source: Restaurant Sales – Dirty Data for Cleaning Training.
"""
from __future__ import annotations
import base64
import io
import html
import math
from pathlib import Path
import pandas as pd
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from restaurant_core import (
    DATA_URL, SOURCE_URL, read_upload, normalize, daily_summary,
    weekly_revenue, weekday_revenue, menu_summary, predict,
)

st.set_page_config(page_title='메뉴인사이트 | AI 음식점 판매 분석',page_icon='🍽️',layout='wide',initial_sidebar_state='expanded')
PURPLE='#8856D7'; DEEP='#34215F'; PINK='#E969B5'; BLUE='#5FA5ED'; SOFT='#F7F4FF'

st.markdown('''<style>
:root{--brand:#7138C8;--ink:#2F2250;--muted:#6C607F}
html,body,[data-testid="stAppViewContainer"]{background:#FCFBFF;color:var(--ink)}
.block-container{padding-top:1.25rem!important;max-width:1380px;padding-bottom:3rem}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#F9F6FF 0%,#F1EEFD 100%)!important;border-right:1px solid #EBE4FB}
[data-testid="stSidebar"] .block-container{padding-top:1rem!important}
[data-testid="stSidebar"] .stButton button{justify-content:flex-start;text-align:left;font-size:1rem;font-weight:700;min-height:45px;border-radius:13px;margin:2px 0}
[data-testid="stSidebar"] .stButton button[kind="primary"]{color:#FFF!important;background:#7138C8!important;border-color:#7138C8!important}
[data-testid="stSidebar"] .stButton button[kind="secondary"]{color:#46316F!important;background:transparent!important;border-color:transparent!important}
[data-testid="stSidebar"] .stButton button[kind="secondary"]:hover{background:#E9E0FB!important;border-color:#E9E0FB!important}
.stButton button[kind="primary"], .stDownloadButton button[kind="primary"]{background:#7138C8!important;border-color:#7138C8!important;color:#FFF!important;font-weight:700!important}
.stButton button[kind="primary"] *, .stDownloadButton button[kind="primary"] *{color:#FFF!important}
.stButton button[kind="secondary"], .stDownloadButton button[kind="secondary"]{background:#FFF!important;color:#4F3388!important;border-color:#DCCCF5!important}
button {border-radius:11px!important;transition:all .14s ease}
button:hover {filter:brightness(.97)}
[data-testid="stFileUploader"]{background:#F8F5FF;border:1.5px dashed #B79BEA;border-radius:16px;padding:10px}
[data-testid="stMetric"]{background:white;border:1px solid #EAE3F8;border-radius:15px;padding:18px 20px;box-shadow:0 5px 18px rgba(62,32,110,.04)}
[data-testid="stMetricLabel"] {color:#5B4A77!important}
[data-testid="stMetricValue"] {color:#3B176F!important}
[data-testid="stDataFrame"] {border-radius:12px;overflow:hidden}
.stAlert{border-radius:14px}
h1,h2,h3{color:#382064!important;letter-spacing:-.5px}
h1{font-size:2.1rem!important}
h2{font-size:1.5rem!important}
h3{font-size:1.1rem!important}
.brand{display:flex;align-items:center;gap:12px;margin:10px 0 7px;font-weight:900;font-size:1.55rem;color:#36136A}
.brand svg{width:37px;height:37px;flex-shrink:0}
.brand-sub{font-size:.77rem;letter-spacing:.2px;color:#78669D;margin:0 0 25px 50px}
.hero{min-height:205px;display:flex;align-items:center;justify-content:space-between;background:linear-gradient(110deg,#FFF 0%,#F8F3FF 62%,#EDE2FF 100%);border:1px solid #ECE3FC;border-radius:24px;overflow:hidden;padding:26px 26px 25px 35px;margin-bottom:22px}
.hero-copy{flex:1;min-width:0;z-index:1}.hero-label{display:inline-block;color:#6739B5;background:#EBE0FE;font-weight:800;font-size:.76rem;border-radius:40px;padding:7px 13px;margin-bottom:9px}
.hero h1{font-size:2.45rem!important;margin:0 0 8px!important;line-height:1.19}
.hero p{color:#594875;font-size:1.04rem;margin:0;line-height:1.6}
.hero img{width:31%;height:176px;object-fit:contain;object-position:center;mix-blend-mode:multiply}
.soft-panel{border:1px solid #E9E0F9;border-radius:19px;background:white;box-shadow:0 5px 16px rgba(54,30,100,.035);padding:19px 22px;margin:9px 0 18px}
.soft-heading{font-weight:850;font-size:1.2rem;color:#3B216B;margin-bottom:7px}
.muted{font-size:.92rem;color:#7B7092;line-height:1.65}
.chip{background:#F3EBFF;color:#6A3EB5;border-radius:20px;padding:5px 10px;font-size:.77rem;display:inline-block;margin-top:5px;font-weight:800}
.section-head{display:flex;align-items:center;gap:9px;margin:13px 0 16px;font-size:1.45rem;font-weight:900;color:#3C236C}
.gradient-note{background:linear-gradient(95deg,#F2EDFF,#E9F4FE,#FCEBF6);border:1px solid #ECE4FA;border-radius:16px;padding:16px 21px;font-size:.93rem;color:#513C78;margin:13px 0}
.note-small{color:#857994;font-size:.82rem}
hr{border-color:#E6E0F1!important}
@media(max-width:860px){.hero{padding:20px}.hero img{display:none}.hero h1{font-size:1.8rem!important}}

/* A: bright lavender, sky and rose — 1st rank is rose, 2–5 violet shades */
[data-testid="stAppViewContainer"]{background:#FDFDFF!important}
[data-testid="stSidebar"]{background:linear-gradient(165deg,#F8F7FF 0%,#F4F1FF 55%,#F7F7FF 100%)!important}
[data-testid="stSidebar"] .stButton button[kind="primary"]{background:linear-gradient(105deg,#8054CF,#A16AE9)!important;color:#FFF!important;border:0!important}
[data-testid="stSidebar"] .stButton button[kind="primary"] *{color:#FFF!important}
.stButton button[kind="primary"],.stDownloadButton button[kind="primary"]{background:linear-gradient(95deg,#8656D0,#A46BE4)!important;color:white!important;border:0!important}
.stButton button[kind="primary"] *, .stDownloadButton button[kind="primary"] * {color:#FFF!important}
.stButton button[kind="secondary"] {color:#573B8A!important}
.stButton button[kind="secondary"] *{color:#573B8A!important}
.stButton button {font-weight:700;min-height:39px}
.brand{color:#2F225F}
.hero{background:linear-gradient(110deg,#FFFFFF 0%,#F4F8FF 35%,#F9EDF9 72%,#F3EBFF 100%);border:1px solid #ECE6F9}
.hero-label{background:#F2E5FF;color:#7342BE}
.hero p{color:#51476F}
[data-testid="stMetric"]{border-color:#E9E4F6}
.dashboard-title{font-size:1.18rem;font-weight:850;color:#30224C;margin:4px 0 12px}
.dashboard-caption{color:#726885;font-size:.83rem;margin-top:-4px;margin-bottom:9px}
.stat-card{min-height:126px;border-radius:17px;padding:18px 19px;border:1px solid rgba(155,134,196,.11);margin-bottom:12px;box-shadow:0 6px 20px rgba(76,40,125,.035)}
.stat-card .stat-label{color:#5D5176;font-size:.91rem;font-weight:700;margin-bottom:9px}
.stat-card .stat-value{color:#30235D;font-size:clamp(1.05rem,1.75vw,1.58rem);font-weight:850;line-height:1.3;overflow-wrap:anywhere;letter-spacing:-.4px}
.stat-card .stat-sub{color:#756A8C;font-size:.76rem;margin-top:6px}
.stat-blue{background:linear-gradient(130deg,#EFF7FF,#E6F2FE)}
.stat-pink{background:linear-gradient(130deg,#FFF4FB,#FCE7F5)}
.stat-purple{background:linear-gradient(130deg,#FAF6FF,#F0E9FF)}
.stat-ice{background:linear-gradient(130deg,#F1FBFF,#EAF5FF)}
.rank-card{background:#FFF;border:1px solid #ECE7F7;border-radius:16px;padding:16px 17px 13px;min-height:337px;box-shadow:0 5px 18px rgba(66,39,125,.03)}
.rank-title{font-size:1.09rem;font-weight:850;color:#362453;margin-bottom:5px}
.rank-sub{font-size:.76rem;color:#786F8C;margin-bottom:18px}
.rank-row{display:flex;align-items:center;gap:9px;margin:0 0 15px;min-width:0}
.rank-badge{width:25px;height:25px;border-radius:50%;background:#EEE7FC;color:#704CBA;flex-shrink:0;display:grid;place-items:center;font-size:.78rem;font-weight:850}
.rank-badge.best{background:#FFE5F1;color:#DC3C8D}
.rank-name{font-size:.78rem;font-weight:700;color:#342850;max-width:118px;width:31%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.rank-bar-track{height:17px;border-radius:5px;background:#F3F0FB;flex:1;min-width:35px;overflow:hidden}
.rank-bar-fill{height:100%;border-radius:5px;min-width:3px}
.rank-number{width:68px;flex-shrink:0;text-align:right;color:#41345F;font-weight:750;font-size:.79rem}
.rank-note{font-size:.77rem;color:#786F8C;margin-top:10px}
.insight-card{border:1px solid #E9E5F4;border-radius:15px;padding:15px 16px;min-height:112px;margin:12px 0 14px;background:linear-gradient(125deg,#FFF,#F8F6FE)}
.insight-card.blue{background:linear-gradient(125deg,#FFF,#EDF6FE)}
.insight-card.pink{background:linear-gradient(125deg,#FFF,#FFF0F8)}
.insight-card h4{font-size:.91rem;color:#5C3D93;margin:0 0 8px!important}
.insight-card p{font-size:.87rem;color:#4A4166;line-height:1.55;margin:0}
.login-heading{padding:16px 0 7px;max-width:650px;margin:0 auto;}
.login-heading h2{font-size:1.9rem!important;margin:7px 0}
.login-heading p{color:#716581;font-size:.98rem;margin:0 0 12px}
@media(max-width:1150px){.rank-name{width:30%;font-size:.71rem}.rank-number{width:53px;font-size:.73rem}}
</style>''',unsafe_allow_html=True)

# Password is stored only in Streamlit Community Cloud Secrets, never in GitHub.
import hmac
try:
    _secret_password = st.secrets.get('APP_PASSWORD')
except Exception:
    _secret_password = None
if not _secret_password:
    st.error('배포 설정에서 Streamlit Secrets에 APP_PASSWORD를 먼저 등록해 주세요.')
    st.stop()
if not st.session_state.get('is_authenticated', False):
    st.markdown('<div class="login-heading"><span class="login-icon">♧</span><h2>메뉴인사이트</h2><p>판매 분석과 수요 예측을 시작하려면 비밀번호를 입력해 주세요.</p></div>',unsafe_allow_html=True)
    with st.form('login_form'):
        _entered_password = st.text_input('비밀번호', type='password')
        _login = st.form_submit_button('입장하기',type='primary',use_container_width=True)
    if _login:
        if hmac.compare_digest(_entered_password, str(_secret_password)):
            st.session_state.is_authenticated = True
            st.rerun()
        else:
            st.error('비밀번호가 일치하지 않습니다.')
    st.stop()

# The exact cooking-hat mark is an SVG, not a platform-dependent emoji.
CHEF='''<svg viewBox="0 0 42 42" aria-hidden="true" fill="none" stroke="#6E3EBB" stroke-width="2.8" stroke-linejoin="round"><path d="M9 24a9 9 0 0 1 2-17 11 11 0 0 1 20 1 8 8 0 0 1 2 16"/><path d="M9 24h24v12H9z"/><path d="M15 24v12M27 24v12" stroke-width="2.2"/></svg>'''
st.sidebar.markdown(f'<div class="brand">{CHEF}<span>메뉴인사이트</span></div><div class="brand-sub">MENU INSIGHT · AI FOOD ANALYTICS</div>',unsafe_allow_html=True)

if 'page' not in st.session_state: st.session_state.page='🏠 홈'
if 'data' not in st.session_state: st.session_state.data=None
if 'source' not in st.session_state: st.session_state.source=None
if 'quality' not in st.session_state: st.session_state.quality={}
if 'forecast' not in st.session_state: st.session_state.forecast=None
if 'store' not in st.session_state: st.session_state.store=None

pages=['🏠 홈','📘 이용 안내','📊 판매 현황 분석','🍽️ 메뉴 분석','✨ AI 수요 예측','📅 운영 계획']
for p in pages:
    if st.sidebar.button(p,key='nav_'+p,type='primary' if st.session_state.page==p else 'secondary',use_container_width=True):
        st.session_state.page=p
        st.rerun()
st.sidebar.markdown('<hr/>',unsafe_allow_html=True)
if st.session_state.data is None:
    st.sidebar.caption('판매 자료를 불러오면 분석 메뉴가 활성화됩니다.')
else:
    st.sidebar.success('데이터 불러오기 완료')
    st.sidebar.caption(st.session_state.source)
    stores=sorted(st.session_state.data['매장명'].unique())
    if len(stores)>1:
        default=stores.index(st.session_state.store) if st.session_state.store in stores else 0
        st.session_state.store=st.sidebar.selectbox('분석할 매장',stores,index=default)
    else:
        st.session_state.store=stores[0]

logo_asset=Path(__file__).parent/'assets'/'restaurant_growth.webp'
if logo_asset.exists():
    img='data:image/webp;base64,' + base64.b64encode(logo_asset.read_bytes()).decode('ascii')
else: img=''

def hero(title='메뉴인사이트',text='음식점 판매 현황 분석부터 다음 날 메뉴별 수요 예측까지'):
    pic=f'<img alt="음식점과 상승 그래프 일러스트" src="{img}"/>' if img else ''
    st.markdown(f'<div class="hero"><div class="hero-copy"><div class="hero-label">AI FOOD ANALYTICS</div><h1>{title}</h1><p>{text}</p></div>{pic}</div>',unsafe_allow_html=True)

def set_data(raw,source):
    try:
        data,stats=normalize(raw)
    except Exception as e:
        st.error('데이터를 읽지 못했어요. '+str(e));return False
    st.session_state.data=data
    st.session_state.quality=stats
    st.session_state.source=source
    st.session_state.store=sorted(data['매장명'].unique())[0]
    st.session_state.forecast=None
    return True

@st.cache_data(ttl=24*3600,show_spinner=False)
def get_kaggle():
    # Public GitHub mirror of the selected Kaggle restaurant sales dataset.
    # We do not claim the educational transactions represent one real restaurant.
    return pd.read_csv(DATA_URL,low_memory=False)

def store_data():
    x=st.session_state.data
    if x is None:return None
    store=st.session_state.store
    return x[x['매장명']==store].copy() if store else x.copy()

def fmt_cash(value):
    if pd.isna(value): return '자료 없음'
    currency='₩' if st.session_state.source and '매장 파일' in st.session_state.source else '자료 통화'
    return (f'₩{value:,.0f}' if currency=='₩' else f'{value:,.0f}')

def data_status(df):
    left,right=st.columns([3,1])
    with left:
        st.markdown(f"<div class='gradient-note'>✅ <b>{st.session_state.source}</b> · {df['날짜'].min():%Y.%m.%d} ~ {df['날짜'].max():%Y.%m.%d} · 메뉴 {df['메뉴명'].nunique()}종</div>",unsafe_allow_html=True)
    with right:
        if st.button('↩ 다른 데이터 사용',use_container_width=True):
            st.session_state.data=None;st.session_state.forecast=None;st.session_state.page='🏠 홈';st.rerun()

def no_data():
    st.info('먼저 홈에서 판매 데이터를 업로드하거나 Kaggle 공개 데이터로 체험해 주세요.')
    if st.button('🏠 홈으로 이동',type='primary'):
        st.session_state.page='🏠 홈';st.rerun()

if st.session_state.page=='🏠 홈':
    hero()
    if st.session_state.data is None:
        st.markdown('<div class="section-head">📂 판매 데이터 불러오기</div>',unsafe_allow_html=True)
        left,right=st.columns([1,1],gap='large')
        with left:
            st.markdown('<div class="soft-panel"><div class="soft-heading">📤 매장 판매 데이터 업로드</div><div class="muted">실제 매장의 날짜별 판매 기록을 분석합니다. 삼계탕처럼 한 가지 메뉴만 판매해도 되고, 판매수량을 모르면 삶은 수량과 남은 수량으로 계산할 수도 있어요.</div><span class="chip">CSV · Excel</span></div>',unsafe_allow_html=True)
            upload=st.file_uploader('판매 기록 파일',type=['csv','xlsx'],label_visibility='visible')
            if upload is not None:
                if st.button('이 데이터로 분석 시작',type='primary',use_container_width=True):
                    if set_data(read_upload(upload),'매장 파일 업로드'):
                        st.session_state.page='📊 판매 현황 분석';st.rerun()
            sample_file=Path(__file__).parent/'sample'/'매장_기록_입력양식.csv'
            if sample_file.exists():
                st.download_button('⬇ 매장 기록 입력양식 다운로드',data=sample_file.read_bytes(),file_name='매장_기록_입력양식.csv',mime='text/csv',use_container_width=True)
        with right:
            st.markdown('<div class="soft-panel"><div class="soft-heading">🧪 Kaggle 공개 데이터 체험</div><div class="muted">다양한 메뉴의 주문·매출 기록으로 앱을 시험합니다. 선택한 공개 데이터에는 일부 결측값과 오류가 포함되어 있어 전처리 후 분석합니다.</div><span class="chip">Restaurant Sales · Dirty Data</span></div>',unsafe_allow_html=True)
            if st.button('Kaggle 데이터로 체험 시작',type='primary',use_container_width=True):
                try:
                    with st.spinner('공개 데이터 불러오고 정제하는 중...'):
                        raw=get_kaggle()
                        if set_data(raw,'Kaggle 음식점 공개 예시'):
                            st.session_state.page='📊 판매 현황 분석';st.rerun()
                except Exception as e:
                    st.error('공개 데이터 자동 불러오기에 실패했어요. 아래에서 Kaggle CSV를 직접 업로드해 주세요.')
                    st.caption(f'네트워크 오류: {type(e).__name__}')
            with st.expander('Kaggle 파일을 직접 업로드하려면'):
                st.link_button('Kaggle 원본 데이터셋 열기',SOURCE_URL,use_container_width=True)
                kaggle_upload=st.file_uploader('restaurant_sales_data.csv 선택',type=['csv'],key='kaggle_file')
                if kaggle_upload is not None and st.button('선택한 Kaggle 파일 분석',use_container_width=True):
                    if set_data(read_upload(kaggle_upload),'Kaggle 음식점 공개 예시'):
                        st.session_state.page='📊 판매 현황 분석';st.rerun()
        st.markdown('<div class="gradient-note">💡 데이터 업로드 전에는 매출 수치나 그래프를 표시하지 않습니다. 불러온 데이터로 판매 현황을 확인하고, <b>AI 수요 예측</b>에서 다음 날 예상 판매량을 계산할 수 있어요.</div>',unsafe_allow_html=True)
    else:
        df=store_data();data_status(df)
        st.markdown('### 분석을 어디서부터 시작할까요?')
        one,two,three=st.columns(3,gap='medium')
        for col,label,page,caption in [
            (one,'📊 판매 현황','📊 판매 현황 분석','주간 매출·요일별 평균 매출'),
            (two,'🍽️ 메뉴 분석','🍽️ 메뉴 분석','판매 TOP 5·메뉴별 매출'),
            (three,'✨ AI 수요 예측','✨ AI 수요 예측','내일 필요한 준비 수량')]:
            with col:
                st.markdown(f'<div class="soft-panel"><div class="soft-heading">{label}</div><div class="muted">{caption}</div></div>',unsafe_allow_html=True)
                if st.button('이동하기',key=page,use_container_width=True):st.session_state.page=page;st.rerun()

elif st.session_state.page=='📊 판매 현황 분석':
    hero('판매 현황 분석','주간 매출과 요일별 차이, 인기 메뉴를 한눈에 확인하세요.')
    if st.session_state.data is None: no_data()
    else:
        df=store_data();data_status(df)
        has_revenue=bool(df['매출액'].notna().any())
        daily=daily_summary(df)
        total_revenue=df['매출액'].sum(min_count=1)
        def stat_card(label,value,desc,tone):
            st.markdown(f'<div class="stat-card stat-{tone}"><div class="stat-label">{html.escape(str(label))}</div><div class="stat-value">{html.escape(str(value))}</div><div class="stat-sub">{html.escape(str(desc))}</div></div>',unsafe_allow_html=True)
        cols=st.columns(4,gap='small')
        with cols[0]:
            stat_card('총 매출액',f'{total_revenue:,.0f}' if has_revenue else '자료 없음', '원본 통화 단위' if 'Kaggle' in st.session_state.source else '원', 'pink')
        with cols[1]:stat_card('총 판매 수량',f"{df['판매수량'].sum():,}개",'분석 기간 합계','blue')
        with cols[2]:stat_card('분석 메뉴 수',f"{df['메뉴명'].nunique():,}종",'판매 기록이 있는 메뉴','purple')
        with cols[3]:stat_card('기록된 날짜',f"{daily['날짜'].nunique():,}일",'매장 판매 기록 기준','ice')
        st.markdown('<div class="dashboard-title">판매 흐름 한눈에 보기</div>',unsafe_allow_html=True)
        col_trend,col_weekday,col_rank=st.columns([1.05,1.0,1.05],gap='medium')
        with col_trend:
            with st.container(border=True):
                st.markdown('#### 📈 주간 매출 추이' if has_revenue else '#### 📈 주간 판매량 추이')
                view=st.selectbox('조회 기간',['최근 8주','최근 12주','전체 기간'],key='sales_range',label_visibility='collapsed')
                w=weekly_revenue(df)
                selected=w.tail(8) if view=='최근 8주' else w.tail(12) if view=='최근 12주' else w
                measure='매출액' if has_revenue else '판매수량'
                fig=go.Figure()
                fig.add_trace(go.Scatter(x=selected['날짜'],y=selected[measure],mode='lines+markers',line=dict(color='#609DEA',width=3),marker=dict(color='#609DEA',size=7),fill='tozeroy',fillcolor='rgba(130,193,252,.16)',hovertemplate='%{x|%m/%d}<br>%{y:,.0f}<extra></extra>'))
                fig.update_layout(height=270,margin=dict(l=12,r=12,t=14,b=8),plot_bgcolor='#FFF',paper_bgcolor='#FFF',font=dict(color='#504466',size=11),showlegend=False)
                fig.update_xaxes(tickformat='%m/%d',showgrid=False,title=None,tickfont=dict(size=10))
                fig.update_yaxes(title=None,gridcolor='#F0ECF7',zeroline=False,tickfont=dict(size=10))
                st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
                if 'Kaggle' in st.session_state.source and has_revenue:
                    st.caption('매출액은 원본 데이터의 금액 단위로 표시됩니다.')
        with col_weekday:
            with st.container(border=True):
                st.markdown('#### 📊 요일별 평균 매출' if has_revenue else '#### 📊 요일별 평균 판매량')
                if has_revenue:
                    wd=weekday_revenue(df)
                    avgcol='매출액'
                else:
                    days= daily.copy();days['요일번호']=days['날짜'].dt.weekday
                    wd=days.groupby('요일번호',as_index=False)['판매수량'].mean().set_index('요일번호').reindex(range(7)).reset_index()
                    wd['요일']=['월','화','수','목','금','토','일']
                    avgcol='판매수량'
                avg_palette=['#91C6F7','#78B2F0','#A8C8F4','#B4A1EE','#C9A4E8','#EB89C7','#D59DDE']
                chart=go.Figure()
                chart.add_trace(go.Bar(x=wd['요일'],y=wd[avgcol],marker_color=avg_palette,hovertemplate='%{x}요일<br>%{y:,.0f}<extra></extra>'))
                chart.update_layout(height=320,margin=dict(l=12,r=9,t=26,b=8),plot_bgcolor='#FFF',paper_bgcolor='#FFF',font=dict(color='#504466',size=11),showlegend=False)
                chart.update_xaxes(title=None,showgrid=False,tickfont=dict(size=11))
                chart.update_yaxes(title=None,gridcolor='#F0ECF7',zeroline=False,tickfont=dict(size=10))
                st.plotly_chart(chart,use_container_width=True,config={'displayModeBar':False})
        with col_rank:
            best=menu_summary(df).head(5)
            max_count=max(1,int(best['판매수량'].max())) if not best.empty else 1
            ranks=[]
            fills=['#EA4D9D','#8155D5','#9972E2','#B399EC','#CEC0F5']
            for rank,(_,row) in enumerate(best.iterrows(),start=1):
                value=int(row['판매수량'])
                fraction=100*value/max_count
                name=html.escape(str(row['메뉴명']),quote=True)
                ranks.append(f'<div class="rank-row"><span class="rank-badge {"best" if rank==1 else ""}">{"★" if rank==1 else rank}</span><span class="rank-name" title="{name}">{name}</span><span class="rank-bar-track"><span class="rank-bar-fill" style="display:block;width:{fraction:.2f}%;background:{fills[min(rank-1,4)]}"></span></span><span class="rank-number">{value:,}개</span></div>')
            markup='<div class="rank-card"><div class="rank-title">🏆 메뉴별 판매 순위 TOP 5</div><div class="rank-sub">가장 많이 팔린 메뉴 순서 · 1위 핑크 강조</div>'+''.join(ranks)+'<div class="rank-note">판매수량 기준 · 메뉴명을 올리면 전체 이름이 표시됩니다.</div></div>'
            st.markdown(markup,unsafe_allow_html=True)
        st.markdown('<div class="dashboard-title">데이터에서 찾은 운영 포인트</div>',unsafe_allow_html=True)
        ins=st.columns(3,gap='small')
        # Avoid interpreting an unfinished last week as a genuine sales decline.
        completed = w[w['날짜']<=df['날짜'].max()]
        if len(completed)>=2:
            curr=completed.iloc[-1][measure];prev=completed.iloc[-2][measure]
            if pd.notna(curr) and pd.notna(prev) and prev>0:
                pct=(curr-prev)/prev*100
                trendtext=f'최근 완료 주 {"매출" if has_revenue else "판매량"}은 직전 완료 주 대비 {abs(pct):.1f}% {"증가" if pct>=0 else "감소"}했습니다. 변화가 일시적인지 다음 주에도 확인해 보세요.'
            else:trendtext='완료된 주의 자료가 충분하지 않습니다. 추세를 보려면 여러 주의 기록을 확보해 보세요.'
        else:trendtext='주간 흐름을 비교하려면 완료된 2주 이상의 판매 기록이 필요합니다.'
        with ins[0]:st.markdown(f'<div class="insight-card blue"><h4>📈 최근 매출 흐름</h4><p>{html.escape(trendtext)}</p></div>',unsafe_allow_html=True)
        valid_days=wd.dropna(subset=[avgcol])
        if not valid_days.empty:
            dayname=html.escape(str(valid_days.sort_values(avgcol,ascending=False).iloc[0]['요일']))
            weekdaytext=f'{dayname}요일의 평균 {"매출" if has_revenue else "판매량"}이 가장 높습니다. 해당 요일의 준비 수량과 근무 인력을 점검해 보세요.'
        else:weekdaytext='요일별 차이를 파악하려면 날짜별 판매 기록이 필요합니다.'
        with ins[1]:st.markdown(f'<div class="insight-card pink"><h4>📅 집중 준비 요일</h4><p>{html.escape(weekdaytext)}</p></div>',unsafe_allow_html=True)
        if not best.empty:
            first=best.iloc[0]
            toptext=f'{first["메뉴명"]}이(가) {int(first["판매수량"]):,}개로 판매량 1위입니다. 이 메뉴의 재료 재고를 우선 확인해 보세요.'
        else:toptext='데이터를 불러오면 인기 메뉴와 운영 참고 사항이 나타납니다.'
        with ins[2]:st.markdown(f'<div class="insight-card"><h4>🍽️ 인기 메뉴 관리</h4><p>{html.escape(toptext)}</p></div>',unsafe_allow_html=True)
        st.caption('운영 코멘트는 현재 데이터를 바탕으로 한 참고 정보입니다. 재고, 휴무일, 품절 여부 등을 함께 검토해 결정하세요.')
        stats=st.session_state.quality
        with st.expander('데이터 전처리 확인'):
            st.write(f"원본 {stats['원본행']:,}건 중 {stats['유효행']:,}건 분석에 사용 · 날짜/메뉴/수량 오류 등으로 {stats['제외행']:,}건 제외 · 수량 복원 {stats['수량복원행']:,}건")
            st.caption('매출액은 제공값을 우선 사용하고, 누락된 행은 판매단가×수량으로 복원합니다. 원본 통화 단위는 별도 확인이 필요합니다.')

elif st.session_state.page=='🍽️ 메뉴 분석':
    hero('메뉴 분석','어떤 메뉴가 많이 팔리고, 매출에 기여하는지 확인해 보세요.')
    if st.session_state.data is None:no_data()
    else:
        df=store_data();data_status(df)
        x=menu_summary(df)
        options=['판매수량','매출액'] if df['매출액'].notna().any() else ['판매수량']
        mode=st.segmented_control('비교 기준',options,default=options[0]) or options[0]
        top=x.sort_values(mode,ascending=False).head(10)
        st.markdown('### 🏆 메뉴별 '+('판매량' if mode=='판매수량' else '매출액')+' 순위 TOP 10')
        max_val=float(top[mode].max()) if not top.empty else 1
        max_val=max(max_val,1)
        shades=['#EA4D9D','#8155D5','#9168DB','#9F7CE1','#B398EA','#C0A7EE','#CEB8F2','#D8C8F6','#E2D7F9','#EAE3FC']
        rank_rows=[]
        for pos,(_,item) in enumerate(top.iterrows(),1):
            label=html.escape(str(item['메뉴명']),quote=True)
            val=float(item[mode]);width=max(2,100*val/max_val)
            pretty=f'{val:,.0f}'+('개' if mode=='판매수량' else '')
            rank_rows.append(f'<div class="rank-row"><span class="rank-badge {"best" if pos==1 else ""}">{"★" if pos==1 else pos}</span><span class="rank-name" title="{label}">{label}</span><span class="rank-bar-track"><span class="rank-bar-fill" style="display:block;width:{width:.2f}%;background:{shades[pos-1]}"></span></span><span class="rank-number">{pretty}</span></div>')
        st.markdown('<div class="rank-card"><div class="rank-sub">1위 핑크 강조 · 나머지 보라색 그라데이션</div>'+''.join(rank_rows)+'</div>',unsafe_allow_html=True)
        st.dataframe(x.rename(columns={'메뉴명':'메뉴','매출액':'매출액 (원본 단위)'}),use_container_width=True,hide_index=True)
        st.caption('판매량 기준 TOP 5와 매출액 기준 TOP 5는 다를 수 있습니다. 음식을 준비할 때는 판매량을, 매출 기여도를 볼 때는 매출액을 참고하세요.')

elif st.session_state.page=='✨ AI 수요 예측':
    hero('AI 수요 예측','기록에 있는 각 메뉴의 내일 판매량을 추정하고, 검증 오차를 함께 확인합니다.')
    if st.session_state.data is None:no_data()
    else:
        df=store_data();data_status(df)
        st.markdown('### ✨ 다음 날 수요 예측')
        st.markdown('<div class="gradient-note">예측 모델은 <b>현재 불러온 음식점 자료만</b> 학습합니다. Kaggle 모델을 실제 매장에 그대로 적용하지 않아요. 날짜별 기록이 짧을 때는 검증 가능한 기본 예측을 사용합니다.</div>',unsafe_allow_html=True)
        a,b=st.columns([1,1])
        with a: period=st.select_slider('예측 기간',options=[1,2,3,4,5,6,7],value=1,format_func=lambda n:'내일 1일' if n==1 else f'향후 {n}일')
        with b: reserve=st.slider('준비 여유율',0,30,10,5,help='AI 예측 판매량에 추가로 준비할 비율입니다. AI가 예측한 비율이 아니라 사용자가 정하는 운영 기준입니다.')
        if st.button('✨ 수요 예측 실행',type='primary',use_container_width=True):
            try:
                with st.spinner('과거 판매 패턴 학습과 검증 중...'):
                    st.session_state.forecast=(predict(df,days=period),reserve,st.session_state.store,st.session_state.source)
            except Exception as e:st.error(str(e))
        record=st.session_state.forecast
        if record and (record[2],record[3])==(st.session_state.store,st.session_state.source):
            result,old_reserve,_,_=record
            st.success('예측 완료 · 사용 방식: '+result.chosen)
            preds=result.daily.copy()
            preds['추천준비량']=(preds['예상판매량']*(1+reserve/100)).apply(math.ceil).astype(int)
            choose_date=preds['날짜'].min()
            today=preds[preds['날짜']==choose_date].sort_values('예상판매량',ascending=False)
            st.markdown(f'### 📅 {choose_date:%Y년 %m월 %d일} 예상 수요')
            c1,c2,c3=st.columns(3)
            c1.metric('전체 예상 판매량',f"{today['예상판매량'].sum():,}개")
            c2.metric('전체 추천 준비 수량',f"{today['추천준비량'].sum():,}개")
            c3.metric('적용한 준비 여유율',f'{reserve}%')
            if len(today)>0:
                fig=px.bar(today.head(15).iloc[::-1],x='예상판매량',y='메뉴명',orientation='h',text='예상판매량')
                fig.update_traces(marker_color=['#C5B0F3' if i % 2 else '#9DCDF6' for i in range(len(today.head(15)))])
                fig.update_layout(height=max(250,min(630,105+29*len(today))),margin=dict(l=8,r=60,t=15,b=10),plot_bgcolor='#FFF',paper_bgcolor='#FFF',yaxis_title='')
                st.plotly_chart(fig,use_container_width=True)
            st.dataframe(preds,hide_index=True,use_container_width=True)
            st.markdown('#### 모델 검증')
            st.dataframe(result.scores,hide_index=True,use_container_width=True)
            st.caption(result.note)
            if df['품절여부'].any() or df['준비수량'].notna().any():
                st.warning('일부 날짜에 품절 기록이나 준비 수량이 있습니다. 품절된 날의 실제 수요는 판매량보다 많았을 수 있으므로 예측을 보수적으로 해석해 주세요.')
            csv=preds.to_csv(index=False).encode('utf-8-sig')
            st.download_button('⬇ 메뉴별 준비 수량 CSV 다운로드',csv,'메뉴인사이트_준비계획.csv','text/csv',use_container_width=True)
        else:
            st.info('예측 실행을 누르면 매장 기록에 맞춰 모델을 학습합니다. 다음 날 닭을 몇 마리 준비할지처럼 한 메뉴에 대한 예측도 가능합니다.')

elif st.session_state.page=='📅 운영 계획':
    hero('운영 계획','다음 날 준비할 음식 수량을 예측 결과와 비교해 계획을 세워보세요.')
    if st.session_state.data is None:no_data()
    elif st.session_state.forecast is None:
        st.info('AI 수요 예측 메뉴에서 먼저 예측을 실행해 주세요.')
        if st.button('✨ AI 수요 예측으로 이동',type='primary'):
            st.session_state.page='✨ AI 수요 예측';st.rerun()
    else:
        record=st.session_state.forecast
        if (record[2],record[3])!=(st.session_state.store,st.session_state.source):
            st.warning('매장 또는 데이터가 바뀌었습니다. AI 수요 예측에서 다시 실행해 주세요.')
        else:
            result,reserve,_,_=record
            future=result.daily.copy()
            future['추천준비량']=(future['예상판매량']*(1+reserve/100)).apply(math.ceil).astype(int)
            st.markdown(f'<div class="gradient-note">예상 판매량에 <b>준비 여유율 {reserve}%</b>를 더해 준비량을 계산했습니다. 재료 소요량·재고·폐기비용까지 최적화한 결과는 아닙니다.</div>',unsafe_allow_html=True)
            st.dataframe(future,hide_index=True,use_container_width=True)
            st.download_button('⬇ 운영 계획표 내려받기',future.to_csv(index=False).encode('utf-8-sig'),file_name='운영계획표.csv',mime='text/csv',type='primary')

else:
    hero('이용 안내','데이터 준비부터 매출 분석, 수요 예측까지')
    for name,desc in [
        ('📁 데이터 준비','필수 열은 날짜, 메뉴명과 판매수량입니다. 판매수량이 없으면 준비수량(삶은수량)·남은수량으로 계산할 수 있습니다. 판매단가 또는 매출액이 있으면 매출 분석도 가능합니다. 매장명과 품절여부는 선택 항목입니다.'),
        ('📈 판매 현황 분석','기록을 불러오면 주간 매출 추이, 요일별 평균 매출, 메뉴별 판매 TOP 5를 확인할 수 있습니다.'),
        ('✨ 다음 날 수요 예측','불러온 매장 데이터만을 사용해 다음 날 메뉴별 판매량을 예측하며, 데이터가 충분할 때 랜덤포레스트와 요일별 평균을 시간순으로 비교합니다.'),
        ('📋 운영 계획','예상 판매량에 사용자가 선택한 여유율을 적용해 준비 수량을 계산하고 CSV 계획표를 내려받을 수 있습니다.'),
        ('⚠️ 해석 시 주의','가상·교육용 Kaggle 자료는 실제 사업체의 성과를 보장하지 않습니다. 품절된 날은 실제 수요를 과소평가할 수 있고, 매장 휴무/기록 누락이 있으면 예측 신뢰도가 낮아집니다.')]:
        st.markdown(f'<div class="soft-panel"><div class="soft-heading">{name}</div><div class="muted">{desc}</div></div>',unsafe_allow_html=True)
    st.markdown('#### Kaggle 공개 데이터 출처')
    st.link_button('Restaurant Sales – Dirty Data for Cleaning Training',SOURCE_URL)
    st.caption('해당 데이터셋은 데이터 정제 훈련용 자료입니다. 실제 삼계탕 가게의 데이터와 혼합하지 않고, 두 데이터는 각각 별도로 분석합니다.')

st.caption('메뉴인사이트 | 예측 결과는 참고용입니다. 매장 자료 업로드 전 개인정보와 고객 식별 정보는 제외해 주세요.')
