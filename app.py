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

# The exact cooking-hat mark is an SVG, not a platform-dependent emoji.
CHEF='''<svg viewBox="0 0 42 42" aria-hidden="true" fill="none" stroke="#6E3EBB" stroke-width="2.8" stroke-linejoin="round"><path d="M9 24a9 9 0 0 1 2-17 11 11 0 0 1 20 1 8 8 0 0 1 2 16"/><path d="M9 24h24v12H9z"/><path d="M15 24v12M27 24v12" stroke-width="2.2"/></svg>'''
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
    st.markdown('<style>.block-container{max-width:680px!important;padding-top:3.2rem!important}.login-heading svg{width:51px;height:51px;margin-bottom:8px}</style>',unsafe_allow_html=True)
    st.markdown(f'<div class="login-heading">{CHEF}<h2>메뉴인사이트</h2><p>판매 분석과 수요 예측을 시작하려면 비밀번호를 입력해 주세요.</p></div>',unsafe_allow_html=True)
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
    st.session_state.preferred_range=None
    for _k in ('period_sales','period_menu','trend_unit'):
        st.session_state.pop(_k,None)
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

# A single uploaded dataset can power different analysis windows.  The selection
# changes displayed analytics only; forecasting always trains on ALL loaded dates.
ANALYSIS_WINDOWS = [
    ('최근 7일', 7), ('최근 4주', 28), ('최근 8주', 56),
    ('최근 3개월', 90), ('최근 6개월', 180), ('최근 1년', 365),
    ('전체 기간', None),
]

def analysis_period_ui(full_df:pd.DataFrame, widget_key:str):
    last = pd.Timestamp(full_df['날짜'].max()).normalize()
    first = pd.Timestamp(full_df['날짜'].min()).normalize()
    covered = (last-first).days+1
    available = [(name,days) for name,days in ANALYSIS_WINDOWS if days is None or covered>=days]
    labels = [name for name,_ in available]
    preferred = st.session_state.get('preferred_range')
    if preferred not in labels:
        preferred = '최근 8주' if covered>=90 else ('최근 4주' if covered>=56 else '전체 기간')
    chosen = st.selectbox('분석 조회 기간',labels,index=labels.index(preferred),key=widget_key,
                          help='데이터에 실제 존재하는 기간만 선택할 수 있습니다. 최근 기간은 업로드된 마지막 기록일 기준입니다.')
    st.session_state.preferred_range=chosen
    n_days=dict(available)[chosen]
    begin = max(first,last-pd.Timedelta(days=n_days-1)) if n_days else first
    filtered = full_df[(full_df['날짜']>=begin)&(full_df['날짜']<=last)].copy()
    n_observed=int(filtered['날짜'].nunique())
    n_calendar=int((last-begin).days+1)
    st.caption(f'📅 선택 기간: {begin:%Y.%m.%d} ~ {last:%Y.%m.%d} · 기록된 날 {n_observed}일 / 달력 기준 {n_calendar}일')
    if n_observed < n_calendar:
        st.caption(f'⚠️ 선택 기간에 기록이 없는 날이 {n_calendar-n_observed}일 있습니다. 0원으로 간주하지 않으며, 휴무일인지 기록 누락인지 확인이 필요합니다.')
    if n_calendar<14:
        st.caption('ℹ️ 짧은 기간: 일별 매출과 메뉴 판매 현황은 볼 수 있지만, 여러 주의 증감이나 반복되는 요일 특성을 판단하기는 어렵습니다.')
    return filtered

def trend_summary(df:pd.DataFrame, unit:str) -> pd.DataFrame:
    z=daily_summary(df)
    if unit=='일별': return z
    z=z.set_index('날짜')
    if unit=='주별':
        return z.resample('W-SUN').agg({'판매수량':lambda a:a.sum(min_count=1),'매출액':lambda a:a.sum(min_count=1)}).reset_index()
    return z.resample('MS').agg({'판매수량':lambda a:a.sum(min_count=1),'매출액':lambda a:a.sum(min_count=1)}).reset_index()

def available_trend_units(df:pd.DataFrame):
    days=int((df['날짜'].max()-df['날짜'].min()).days+1)
    opts=['일별']
    if days>=14:opts.append('주별')
    if days>=60:opts.append('월별')
    default='월별' if days>=180 else ('주별' if days>=14 else '일별')
    return opts,default


def allocate_preparation(predicted: pd.DataFrame, reserve_pct: int) -> pd.DataFrame:
    """Allocate the global safety buffer across menus without excess rounding.

    Per-day rounded target == ceil(sum(predicted counts) * (1 + pct / 100)).
    The additional portions go to menus in proportion to expected demand.
    """
    result=[]
    for _, group in predicted.groupby('날짜', sort=True):
        z=group.copy().reset_index(drop=True)
        qty=z['예상판매량'].clip(lower=0).astype(int)
        total=int(qty.sum())
        extra=max(0, math.ceil(total * reserve_pct / 100))
        additions=[0]*len(z)
        if total>0 and extra:
            quotas=[extra * int(q) / total for q in qty]
            additions=[math.floor(q) for q in quotas]
            remainder=extra-sum(additions)
            order=sorted(range(len(z)),
                         key=lambda i:(-(quotas[i]-additions[i]), -int(qty.iloc[i]), str(z.loc[i,'메뉴명'])))
            for i in order[:remainder]: additions[i]+=1
        z['추천준비량']=[int(q)+additions[i] for i,q in enumerate(qty)]
        result.append(z)
    return pd.concat(result, ignore_index=True) if result else predicted.copy()


def amount_short(value, is_revenue=True):
    """Compact, unambiguous Plotly label for a narrow 7-day chart."""
    if pd.isna(value):return ''
    value=float(value)
    # The Kaggle educational dataset does not establish a won denomination.
    if is_revenue and st.session_state.source and '매장 파일' in st.session_state.source:
        return f'{value/10000:,.0f}만' if abs(value)>=10000 else f'{value:,.0f}'
    if abs(value)>=1_000_000:return f'{value/1_000_000:.1f}M'
    if abs(value)>=10_000:return f'{value/1000:.0f}k'
    if abs(value)>=1000:return f'{value/1000:.1f}k'
    return f'{value:,.0f}'


def growth_display(current: int, comparison):
    """Change against previous day's actual if present, else not available."""
    if pd.isna(comparison):return '—'
    before=int(comparison)
    if before==0:
        return '전일 0개' if current>0 else '변화 없음'
    change=(current-before)/before*100
    if change>0.05:return f'▲ +{change:.1f}%'
    if change< -0.05:return f'▼ {change:.1f}%'
    return '＝ 0.0%'


def forecast_rank_card(day_df: pd.DataFrame):
    """Five rows: rose best-seller and graded lavender for other four."""
    top=day_df.sort_values(['예상판매량','메뉴명'],ascending=[False,True]).head(5)
    largest=max(1,int(top['예상판매량'].max())) if not top.empty else 1
    swatches=['#E752A6','#7951CD','#936BE0','#B198EB','#CEC1F3']
    lines=[]
    for number,(_,row) in enumerate(top.iterrows(),1):
        val=int(row['예상판매량']); ratio=100*val/largest
        name=html.escape(str(row['메뉴명']),quote=True)
        badge='★' if number==1 else str(number)
        style='best' if number==1 else ''
        lines.append(f'<div class="rank-row"><span class="rank-badge {style}">{badge}</span>'
                     f'<span class="rank-name" title="{name}">{name}</span>'
                     f'<span class="rank-bar-track"><span class="rank-bar-fill" '
                     f'style="display:block;width:{ratio:.1f}%;background:{swatches[number-1]}"></span></span>'
                     f'<span class="rank-number">{val:,}개</span></div>')
    return ('<div class="rank-card"><div class="rank-title">🏆 예상 판매량 TOP 5</div>'
            '<div class="rank-sub">예측 수량 기준 · 1위 핑크 강조</div>'
            +''.join(lines)+'</div>')

def data_status(df):
    # Context only; the sidebar already provides navigation, and the home page
    # is always the place to load a different file or restart the public demo.
    st.markdown(
        f"<div class='gradient-note'>✅ <b>{html.escape(str(st.session_state.source))}</b> · "
        f"{df['날짜'].min():%Y.%m.%d} ~ {df['날짜'].max():%Y.%m.%d} · "
        f"메뉴 {df['메뉴명'].nunique()}종</div>", unsafe_allow_html=True
    )

def no_data():
    st.info('먼저 홈에서 판매 데이터를 업로드하거나 Kaggle 공개 데이터로 체험해 주세요.')
    if st.button('🏠 홈으로 이동',type='primary'):
        st.session_state.page='🏠 홈';st.rerun()

if st.session_state.page=='🏠 홈':
    hero()
    if st.session_state.data is not None:
        # Keep the upload/demo choices visible even after data has been loaded.
        # No secondary landing page and no navigation-button duplicates.
        data_status(store_data())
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
        st.markdown('<div class="soft-panel"><div class="soft-heading">🧪 Kaggle 공개 데이터 체험</div><div class="muted">다양한 메뉴의 주문·매출 기록으로 분석 기능을 살펴봅니다. 선택한 공개 데이터에는 일부 결측값과 오류가 포함되어 있어 전처리 후 분석합니다.</div><span class="chip">Restaurant Sales · Dirty Data</span></div>',unsafe_allow_html=True)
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
    if st.session_state.data is None:
        st.markdown('<div class="gradient-note">💡 데이터 업로드 전에는 매출 수치나 그래프를 표시하지 않습니다. 데이터를 불러오면 왼쪽 메뉴에서 <b>판매 현황 분석·메뉴 분석·AI 수요 예측·운영 계획</b>을 확인할 수 있어요.</div>',unsafe_allow_html=True)

elif st.session_state.page=='📊 판매 현황 분석':
    hero('판매 현황 분석','주간 매출과 요일별 차이, 인기 메뉴를 한눈에 확인하세요.')
    if st.session_state.data is None: no_data()
    else:
        full_df=store_data();data_status(full_df)
        df=analysis_period_ui(full_df, 'period_sales')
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
                st.markdown('#### 📈 매출 추이' if has_revenue else '#### 📈 판매량 추이')
                units,recommended=available_trend_units(df)
                selected_unit=st.selectbox('추이 표시 단위',units,index=units.index(recommended),
                                          key='trend_unit',help='기록 기간이 길수록 주별·월별로 묶어서 볼 수 있습니다.')
                selected=trend_summary(df,selected_unit)
                w=weekly_revenue(df)
                measure='매출액' if has_revenue else '판매수량'
                fig=go.Figure()
                fig.add_trace(go.Scatter(x=selected['날짜'],y=selected[measure],mode='lines+markers',connectgaps=False,line=dict(color='#609DEA',width=3),marker=dict(color='#609DEA',size=7),fill='tozeroy',fillcolor='rgba(130,193,252,.16)',hovertemplate='%{x|%Y/%m/%d}<br>%{y:,.0f}<extra></extra>'))
                fig.update_layout(height=270,margin=dict(l=12,r=12,t=14,b=8),plot_bgcolor='#FFF',paper_bgcolor='#FFF',font=dict(color='#504466',size=11),showlegend=False)
                fig.update_xaxes(tickformat='%Y.%m' if selected_unit=='월별' else '%m/%d',showgrid=False,title=None,tickfont=dict(size=10))
                fig.update_yaxes(title=None,gridcolor='#F0ECF7',zeroline=False,tickfont=dict(size=10))
                st.plotly_chart(fig,use_container_width=True,config={'displayModeBar':False})
                st.caption('주별·월별 그래프의 양끝은 기간 중 일부 날짜만 포함할 수 있습니다.' if selected_unit!='일별' else '일별 그래프는 실제 판매 기록이 있는 날짜만 연결합니다.')
                if 'Kaggle' in st.session_state.source and has_revenue:
                    st.caption('매출액은 Kaggle 원본 데이터의 금액 단위로 표시됩니다. 원화가 아닐 수 있습니다.')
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
                weekday_dates = daily_summary(df)['날짜']
                weekday_counts=weekday_dates.dt.weekday.value_counts()
                if weekday_counts.max()<=1:
                    st.caption('요일마다 관측이 최대 1일뿐입니다. 반복적인 요일 패턴이 아닌 해당 날짜의 매출로 해석하세요.')
                elif (weekday_counts < 2).any():
                    st.caption('일부 요일은 기록이 1일뿐이므로 요일별 평균을 비교할 때 주의하세요.')
                # A lollipop chart stays legible even with seven near-identical weekday averages.
                # Missing weekday values are omitted rather than treated as zero.
                valid_weekdays=wd.dropna(subset=[avgcol]).copy()
                chart=go.Figure()
                if valid_weekdays.empty:
                    st.info('요일별 비교에 사용할 기록이 없습니다.')
                else:
                    top_val=float(valid_weekdays[avgcol].max())
                    peak=valid_weekdays.sort_values([avgcol,'요일'],ascending=[False,True]).iloc[0]['요일']
                    ordered_days=['월','화','수','목','금','토','일']
                    colors={d:('#ED59A9' if d==peak else '#A88BE5') for d in ordered_days}
                    for _,entry in valid_weekdays.iterrows():
                        day=entry['요일'];val=float(entry[avgcol]);color=colors[day]
                        chart.add_trace(go.Scatter(x=[day,day],y=[0,val],mode='lines',
                            line=dict(color=color,width=3.5),hoverinfo='skip',showlegend=False))
                    chart.add_trace(go.Scatter(
                        x=valid_weekdays['요일'],y=valid_weekdays[avgcol],
                        mode='markers+text',
                        marker=dict(size=15,color=[colors[d] for d in valid_weekdays['요일']],
                                    line=dict(color='white',width=2)),
                        text=[amount_short(v,has_revenue) for v in valid_weekdays[avgcol]],
                        textposition='top center',
                        textfont=dict(size=11,color='#3C2A63',family='Arial'),
                        customdata=valid_weekdays['요일']+'요일',
                        hovertemplate='%{customdata}<br>%{y:,.0f}<extra></extra>',
                        showlegend=False))
                    ymax=max(1,top_val)*1.22
                    chart.update_layout(height=320,margin=dict(l=9,r=8,t=45,b=10),
                        plot_bgcolor='#FFF',paper_bgcolor='#FFF',
                        font=dict(color='#504466',size=11),showlegend=False)
                    chart.update_xaxes(type='category',categoryorder='array',categoryarray=ordered_days,
                        title=None,showgrid=False,showline=True,linecolor='#E9E3F7',
                        tickfont=dict(size=11,color='#403354'))
                    chart.update_yaxes(title=None,range=[0,ymax],gridcolor='#F0ECF7',
                        zeroline=False,tickfont=dict(size=10))
                    st.plotly_chart(chart,use_container_width=True,config={'displayModeBar':False})
                    st.caption(f'💗 {peak}요일의 평균이 가장 높습니다. 원 위 숫자는 요일별 평균값입니다.')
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
        # Compare only completed weeks; missing-day gaps weaken the inference.
        week_full = weekly_revenue(df)
        week_complete = week_full[week_full['날짜']<=df['날짜'].max()]
        first_week_end = pd.Timestamp(df['날짜'].min()) + pd.Timedelta(days=6-df['날짜'].min().weekday())
        if pd.Timestamp(df['날짜'].min()).weekday()!=0:
            week_complete=week_complete[week_complete['날짜']>first_week_end]
        if len(week_complete)>=2:
            prev,curr=week_complete.iloc[-2][measure],week_complete.iloc[-1][measure]
            if pd.notna(prev) and pd.notna(curr) and prev>0:
                pct=(curr-prev)/prev*100
                trendtext=f'기록이 있는 최근 두 완료 주의 {"매출" if has_revenue else "판매량"} 합계가 {abs(pct):.1f}% {"증가" if pct>=0 else "감소"}했습니다. 휴무·누락과 영업일 수를 확인한 뒤 운영 계획에 반영하세요.'
            else: trendtext='비교할 두 주의 매출 기록이 부족합니다.'
        else: trendtext='두 번 이상의 완료된 주간 기록이 없어 주간 증감을 판단하기 어렵습니다.'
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
        st.caption('운영 코멘트는 선택한 조회 기간의 기록을 바탕으로 합니다. 휴무·누락일이 있으면 수치가 왜곡될 수 있으므로 재고·품절 여부와 함께 판단하세요.')
        stats=st.session_state.quality
        with st.expander('데이터 전처리 확인'):
            st.write(f"원본 {stats['원본행']:,}건 중 {stats['유효행']:,}건 분석에 사용 · 날짜/메뉴/수량 오류 등으로 {stats['제외행']:,}건 제외 · 수량 복원 {stats['수량복원행']:,}건")
            st.caption('매출액은 제공값을 우선 사용하고, 누락된 행은 판매단가×수량으로 복원합니다. 원본 통화 단위는 별도 확인이 필요합니다.')

elif st.session_state.page=='🍽️ 메뉴 분석':
    hero('메뉴 분석','어떤 메뉴가 많이 팔리고, 매출에 기여하는지 확인해 보세요.')
    if st.session_state.data is None:no_data()
    else:
        full_df=store_data();data_status(full_df)
        df=analysis_period_ui(full_df, 'period_menu')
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
    hero('AI 수요 예측','마지막 판매 기록 다음 날부터의 메뉴별 수요를 예측합니다.')
    if st.session_state.data is None:no_data()
    else:
        df=store_data();data_status(df)
        st.caption('예측은 판매 현황에서 선택한 조회 기간과 무관하게 현재 불러온 전체 매장 기록을 사용합니다.')
        st.markdown('### ✨ 다음 날 수요 예측')
        last_record = pd.Timestamp(df['날짜'].max()).normalize()
        today_kr = pd.Timestamp.now(tz='Asia/Seoul').tz_localize(None).normalize()
        if (today_kr-last_record).days>2:
            st.warning(f'마지막 판매 기록일은 {last_record:%Y.%m.%d}입니다. 이번 예측은 그 다음 날부터 시작하며, 오늘을 기준으로 한 내일 예측은 아닙니다. 최근 판매 자료를 추가하면 예측 기준일도 업데이트됩니다.')
        st.markdown('<div class="gradient-note">예측 모델은 <b>현재 불러온 음식점 자료만</b> 학습합니다. Kaggle 모델을 실제 매장에 그대로 적용하지 않습니다. <b>예측 시작일은 업로드한 마지막 기록의 다음 날</b>이며, 학습 기록이 짧으면 정교한 AI 예측이 제한됩니다.</div>',unsafe_allow_html=True)
        a,b=st.columns([1,1])
        with a: period=st.select_slider('예측 기간',options=[1,2,3,4,5,6,7],value=1,format_func=lambda n:'마지막 기록 다음 날(1일)' if n==1 else f'마지막 기록 이후 {n}일')
        with b: reserve=st.slider('준비 여유율',0,30,10,5,help='AI 예측 판매량에 추가로 준비할 비율입니다. AI가 예측한 비율이 아니라 사용자가 정하는 운영 기준입니다.')
        if st.button('✨ 수요 예측 실행',type='primary',use_container_width=True):
            try:
                with st.spinner('과거 판매 패턴 학습과 검증 중...'):
                    st.session_state.forecast=(predict(df,days=period),reserve,st.session_state.store,st.session_state.source)
            except Exception as e:st.error(str(e))
        record=st.session_state.forecast
        if record and (record[2],record[3])==(st.session_state.store,st.session_state.source):
            result,old_reserve,_,_=record
            if reserve!=old_reserve:
                st.session_state.forecast=(result,reserve,st.session_state.store,st.session_state.source)
            preds=allocate_preparation(result.daily,reserve)
            st.success('예측 완료 · 사용 방식: '+result.chosen)
            all_dates=sorted(pd.to_datetime(preds['날짜']).unique())
            chosen_day=st.selectbox('결과를 확인할 날짜',all_dates,
                format_func=lambda d:f"{pd.Timestamp(d):%Y년 %m월 %d일} ({['월','화','수','목','금','토','일'][pd.Timestamp(d).weekday()]})",
                key='forecast_day')
            chosen_day=pd.Timestamp(chosen_day)
            today=preds[pd.to_datetime(preds['날짜'])==chosen_day].copy().sort_values(
                ['예상판매량','메뉴명'],ascending=[False,True])
            st.markdown(f'### 📅 {chosen_day:%Y년 %m월 %d일} 예상 수요')
            c1,c2,c3=st.columns(3,gap='small')
            with c1:
                st.markdown(f'<div class="stat-card stat-pink"><div class="stat-label">전체 예상 판매량</div>'
                    f'<div class="stat-value">{int(today["예상판매량"].sum()):,}개</div>'
                    '<div class="stat-sub">선택한 날짜 예측 합계</div></div>',unsafe_allow_html=True)
            with c2:
                st.markdown(f'<div class="stat-card stat-blue"><div class="stat-label">추천 준비 수량</div>'
                    f'<div class="stat-value">{int(today["추천준비량"].sum()):,}개</div>'
                    f'<div class="stat-sub">전체 여유율 {reserve}%를 메뉴별 배분</div></div>',unsafe_allow_html=True)
            with c3:
                st.markdown(f'<div class="stat-card stat-purple"><div class="stat-label">예측 메뉴 수</div>'
                    f'<div class="stat-value">{today["메뉴명"].nunique():,}종</div>'
                    '<div class="stat-sub">전체 메뉴를 오른쪽 결과표에서 확인</div></div>',unsafe_allow_html=True)

            forecast_cols=st.columns([1,1.22],gap='medium')
            with forecast_cols[0]:
                st.markdown(forecast_rank_card(today),unsafe_allow_html=True)
            with forecast_cols[1]:
                st.markdown('<div class="dashboard-title">📋 전체 메뉴별 예측 결과</div>',unsafe_allow_html=True)
                yesterday=chosen_day-pd.Timedelta(days=1)
                if yesterday<=last_record:
                    previous_day=df[df['날짜']==yesterday]
                    if not previous_day.empty:
                        previous=previous_day.groupby('메뉴명')['판매수량'].sum()
                        previous_kind='전일 실제 판매량'
                        st.caption('증감률은 직전 날짜의 **실제 판매량 대비 예측 판매량**입니다. 요일 차이를 고려해 해석하세요.')
                    else:
                        previous=pd.Series(dtype=float)
                        previous_kind='전일 실제 판매량'
                        st.caption('직전 날짜에 판매 기록이 없어 전일 대비 증감률을 계산하지 않았습니다.')
                else:
                    previous=preds[pd.to_datetime(preds['날짜'])==yesterday].set_index('메뉴명')['예상판매량']
                    previous_kind='전일 예상 판매량'
                    st.caption('둘째 날 이후는 **전날 예측값 대비 변화율**입니다. 전일 실적이 아닙니다.')
                view=today[['메뉴명','예상판매량','추천준비량']].copy()
                view[previous_kind]=view['메뉴명'].map(previous)
                view['증감률']=[growth_display(int(v),p) for v,p in
                               zip(view['예상판매량'],view[previous_kind])]
                view=view.rename(columns={'메뉴명':'메뉴','예상판매량':'예상 판매량','추천준비량':'추천 준비량'})
                view[previous_kind]=view[previous_kind].map(lambda n:f'{int(n):,}개' if pd.notna(n) else '—')
                view['예상 판매량']=view['예상 판매량'].map(lambda n:f'{int(n):,}개')
                view['추천 준비량']=view['추천 준비량'].map(lambda n:f'{int(n):,}개')
                view=view[['메뉴','예상 판매량',previous_kind,'증감률','추천 준비량']]
                # Colored change arrows remain legible in the sortable Streamlit table.
                try:
                    style=view.style.map(
                        lambda v:'color: #D93E94; font-weight: bold' if str(v).startswith('▲')
                            else ('color: #427DC8; font-weight: bold' if str(v).startswith('▼')
                                else ''),subset=['증감률'])
                    st.dataframe(style,hide_index=True,use_container_width=True,
                                 height=min(480,48+36*len(view)))
                except Exception:
                    st.dataframe(view,hide_index=True,use_container_width=True,
                                 height=min(480,48+36*len(view)))
                st.caption('수량이 0인 메뉴의 증감률은 계산하지 않습니다. 판매 기록이 없는 날짜는 0개로 간주하지 않습니다.')

            st.markdown('<div class="dashboard-title">💡 AI 운영 제안</div>',unsafe_allow_html=True)
            if not today.empty:
                top=today.iloc[0]
                total_pred=int(today['예상판매량'].sum())
                total_prep=int(today['추천준비량'].sum())
                words=[f'{top["메뉴명"]}의 예상 수요가 {int(top["예상판매량"]):,}개로 가장 높습니다. '
                       f'추천 준비 수량 {int(top["추천준비량"]):,}개를 우선 확인하세요.',
                       f'전체 예상 판매량은 {total_pred:,}개이며, 선택한 여유율 {reserve}%를 반영하면 '
                       f'{total_prep:,}개를 준비하는 계획입니다. 실제 재고와 재료 사정을 함께 확인하세요.']
                if previous_kind=='전일 실제 판매량' and not previous.empty:
                    day_actual=int(previous.sum())
                    if day_actual>0:
                        change=(total_pred-day_actual)/day_actual*100
                        words.append(f'전체 예상 판매량은 직전 기록일의 실제 판매량 {day_actual:,}개에 비해 '
                                     f'{abs(change):.1f}% {"높습니다" if change>=0 else "낮습니다"}. '
                                     '요일·휴무·품절 차이가 있으므로 이 수치만으로 증감을 단정하지 마세요.')
                for i,txt in enumerate(words):
                    style=['pink','blue',''][i%3]
                    st.markdown(f'<div class="insight-card {style}"><h4>{["🍽️ 주요 메뉴","📦 준비 수량","📅 전일과의 비교"][i]}</h4>'
                                f'<p>{html.escape(txt)}</p></div>',unsafe_allow_html=True)
            st.caption('예측값은 실제 판매량을 보장하지 않습니다. 일부 날짜에 품절·휴무·기록 누락이 있으면 수요가 왜곡될 수 있습니다.')
            st.markdown('#### 모델 검증')
            if not result.scores.empty and result.scores['MAE'].notna().any():
                st.dataframe(result.scores,hide_index=True,use_container_width=True)
            else:
                st.caption('검증할 관측 기간이 충분하지 않아 예측 오차를 계산하지 않았습니다.')
            st.caption(result.note)
            if df['품절여부'].any() or df['준비수량'].notna().any():
                st.warning('일부 날짜에 품절 기록이나 준비 수량이 있습니다. 품절된 날의 실제 수요는 판매량보다 많았을 수 있으므로 예측을 보수적으로 해석해 주세요.')
            with st.expander('선택한 모든 예측 날짜의 메뉴별 수량 확인'):
                st.dataframe(preds,hide_index=True,use_container_width=True)
            csv=preds.to_csv(index=False).encode('utf-8-sig')
            st.download_button('⬇ 메뉴별 준비 수량 CSV 다운로드',csv,'메뉴인사이트_준비계획.csv','text/csv',use_container_width=True)
        else:
            st.info('예측 실행을 누르면 업로드한 기록을 기준으로 수요를 추정합니다. 실제 내일의 준비 수량을 계산하려면 전날까지의 최신 기록이 필요합니다.')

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
            future=allocate_preparation(result.daily,reserve)
            st.markdown(f'<div class="gradient-note">예상 판매량에 <b>준비 여유율 {reserve}%</b>를 더해 준비량을 계산했습니다. 재료 소요량·재고·폐기비용까지 최적화한 결과는 아닙니다.</div>',unsafe_allow_html=True)
            st.dataframe(future,hide_index=True,use_container_width=True)
            st.download_button('⬇ 운영 계획표 내려받기',future.to_csv(index=False).encode('utf-8-sig'),file_name='운영계획표.csv',mime='text/csv',type='primary')

else:
    hero('이용 안내','데이터 준비부터 매출 분석, 수요 예측까지')
    for name,desc in [
        ('📁 데이터 준비','필수 열은 날짜, 메뉴명과 판매수량입니다. 판매수량이 없으면 준비수량(삶은수량)·남은수량으로 계산할 수 있습니다. 판매단가 또는 매출액이 있으면 매출 분석도 가능합니다. 매장명과 품절여부는 선택 항목입니다.'),
        ('📈 판매 현황 분석','선택한 기간에 따라 일별·주별·월별 매출 추이와 요일별 평균 매출, 메뉴별 판매 TOP 5를 볼 수 있습니다. 기록이 7일뿐이면 일별 현황 중심으로 표시하며, 긴 데이터는 최근 7일·4주·3개월·1년·전체 기간 등으로 조회할 수 있습니다.'),
        ('✨ 다음 날 수요 예측','기록일이 14일 이상이면 요일별 과거 평균으로 추정하고, 기록일 70일 이상이며 기간과 밀도가 충분하면 랜덤포레스트를 추가 학습해 최근 관측일의 검증 오차를 비교합니다. 중간에 기록이 없는 날은 0매출로 만들지 않습니다. 기준일은 마지막 판매 기록일입니다.'),
        ('📋 운영 계획','예상 판매량에 사용자가 선택한 여유율을 적용해 준비 수량을 계산하고 CSV 계획표를 내려받을 수 있습니다.'),
        ('⚠️ 해석 시 주의','가상·교육용 Kaggle 자료는 실제 사업체의 성과를 보장하지 않습니다. 품절된 날은 실제 수요를 과소평가할 수 있고, 매장 휴무/기록 누락이 있으면 예측 신뢰도가 낮아집니다.')]:
        st.markdown(f'<div class="soft-panel"><div class="soft-heading">{name}</div><div class="muted">{desc}</div></div>',unsafe_allow_html=True)
    st.markdown('#### Kaggle 공개 데이터 출처')
    st.link_button('Restaurant Sales – Dirty Data for Cleaning Training',SOURCE_URL)
    st.caption('해당 데이터셋은 데이터 정제 훈련용 자료입니다. 실제 삼계탕 가게의 데이터와 혼합하지 않고, 두 데이터는 각각 별도로 분석합니다.')

st.caption('메뉴인사이트 | 예측 결과는 참고용입니다. 매장 자료 업로드 전 개인정보와 고객 식별 정보는 제외해 주세요.')
