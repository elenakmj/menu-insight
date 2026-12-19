"""MenuInsight: data normalization, transparent baselines and one-step demand ML.

All data used for training belongs to the dataset currently loaded by the user.
No privately uploaded data is sent to an external API by this code.
"""
from __future__ import annotations

import io
from dataclasses import dataclass
from datetime import timedelta
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error

DATA_URL = 'https://raw.githubusercontent.com/meharinhasnapuspo/Restaurant-Sales-Performance-and-Dashboards/main/restaurant_sales_data.csv'
SOURCE_URL = 'https://www.kaggle.com/datasets/ahmedmohamed2003/restaurant-sales-dirty-data-for-cleaning-training'

CANON = {
    '날짜': ['날짜','판매일','판매날짜','판매일자','주문일','주문일자','order date','transaction date','date','sales date'],
    '메뉴명': ['메뉴명','메뉴','음식명','상품명','품목','item','menu','menu item','product','product name'],
    '판매수량': ['판매수량','수량','주문수량','quantity','qty','units sold','units'],
    '판매단가': ['판매단가','단가','가격','price','unit price','price per unit','unit_price'],
    '매출액': ['매출액','매출','주문금액','결제금액','order total','total spent','revenue','sales','total'],
    '매장명': ['매장명','지점','지점명','점포명','store','branch','store name','center'],
    '준비수량': ['준비수량','삶은수량','준비량','planned qty','prepared qty'],
    '남은수량': ['남은수량','잔여수량','남은닭','남은닭수','남은마릿수','남은닭마릿수','unsold qty','leftover qty'],
    '품절여부': ['품절여부','품절','매진여부','sold out','stockout'],
}

def read_upload(upload) -> pd.DataFrame:
    name = upload.name.lower()
    raw = upload.getvalue()
    if name.endswith(('.xlsx','.xls')):
        return pd.read_excel(io.BytesIO(raw), engine='openpyxl')
    for enc in ('utf-8-sig', 'cp949', 'euc-kr', 'utf-8'):
        try:
            return pd.read_csv(io.BytesIO(raw), encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(io.BytesIO(raw), encoding='latin-1')

def _num(series: pd.Series) -> pd.Series:
    v = series.astype(str).str.replace(r'[^\d.,\-]', '', regex=True).str.replace(',', '',regex=False)
    return pd.to_numeric(v, errors='coerce')

def normalize(raw: pd.DataFrame) -> tuple[pd.DataFrame,dict]:
    x = raw.copy()
    normalized_names = {str(c).strip().lower().replace('_',' '): c for c in x.columns}
    rename = {}
    for canonical, candidates in CANON.items():
        for key in candidates:
            if key in normalized_names:
                rename[normalized_names[key]] = canonical
                break
    x = x.rename(columns=rename)
    required = {'날짜','메뉴명'}
    missing = required.difference(x.columns)
    if missing:
        raise ValueError('필수 열이 없습니다: ' + ', '.join(sorted(missing)) + ' (날짜 / 메뉴명 필수)')
    if '판매수량' not in x and not {'준비수량','남은수량'}.issubset(x.columns):
        raise ValueError('판매수량 열이 필요합니다. 또는 준비수량(삶은수량)과 남은수량으로 판매량을 계산할 수 있습니다.')
    if '판매수량' not in x: x['판매수량'] = np.nan
    before = len(x)
    x['날짜'] = pd.to_datetime(x['날짜'], errors='coerce').dt.normalize()
    x['메뉴명'] = x['메뉴명'].astype('string').str.strip()
    x['메뉴명'] = x['메뉴명'].replace({'':pd.NA,'ERROR':pd.NA,'UNKNOWN':pd.NA,'None':pd.NA,'nan':pd.NA,'N/A':pd.NA,'?':pd.NA})
    for col in ('판매수량','판매단가','매출액','준비수량','남은수량'):
        if col in x: x[col] = _num(x[col])
    derived = 0
    if {'준비수량','남은수량'}.issubset(x.columns):
        can_derive = x['판매수량'].isna() & x['준비수량'].ge(0) & x['남은수량'].ge(0) & x['준비수량'].ge(x['남은수량'])
        derived=int(can_derive.sum())
        x.loc[can_derive,'판매수량'] = x.loc[can_derive,'준비수량'] - x.loc[can_derive,'남은수량']
    if '판매단가' not in x: x['판매단가'] = np.nan
    if '매출액' not in x: x['매출액'] = np.nan
    missing_qty = x['판매수량'].isna() & x['판매단가'].gt(0) & x['매출액'].ge(0)
    ratio = x['매출액'] / x['판매단가'].replace(0,np.nan)
    reconstruct = missing_qty & ratio.notna() & np.isclose(ratio, ratio.round(), atol=0.05)
    restored = int(reconstruct.sum()); x.loc[reconstruct,'판매수량'] = ratio[reconstruct].round()
    missing_price = x['판매단가'].isna() & x['판매수량'].gt(0) & x['매출액'].ge(0)
    x.loc[missing_price, '판매단가'] = x.loc[missing_price,'매출액'] / x.loc[missing_price,'판매수량']
    missing_rev = x['매출액'].isna() & x['판매수량'].ge(0) & x['판매단가'].ge(0)
    x.loc[missing_rev, '매출액'] = x.loc[missing_rev,'판매수량'] * x.loc[missing_rev,'판매단가']
    x = x[x['날짜'].notna() & x['메뉴명'].notna() & x['판매수량'].ge(0) & np.isclose(x['판매수량'],x['판매수량'].round())].copy()
    x['판매수량'] = x['판매수량'].astype(int)
    x['매장명'] = (x['매장명'].astype(str).str.strip() if '매장명' in x else '기본 매장')
    x['매장명'] = x['매장명'].replace({'nan':'기본 매장','None':'기본 매장','':'기본 매장'})
    if '품절여부' in x:
        x['품절여부'] = x['품절여부'].astype(str).str.lower().isin(['1','y','yes','true','품절','매진','o'])
    else: x['품절여부'] = False
    if '준비수량' not in x: x['준비수량'] = np.nan
    x['매출액'] = x['매출액'].where(x['매출액'].ge(0), np.nan)
    x['판매단가'] = x['판매단가'].where(x['판매단가'].ge(0), np.nan)
    x = x.sort_values('날짜').reset_index(drop=True)
    if x.empty: raise ValueError('유효한 판매 기록이 없습니다. 날짜·메뉴명·판매수량을 확인해 주세요.')
    stats = {'원본행':before, '유효행':len(x), '제외행':before-len(x), '수량복원행':restored, '준비잔여로산출행':derived,
             '기간일수':int((x['날짜'].max()-x['날짜'].min()).days+1),
             '매출확인행':int(x['매출액'].notna().sum())}
    return x,stats

def daily_summary(df:pd.DataFrame) -> pd.DataFrame:
    return df.groupby('날짜',as_index=False).agg(판매수량=('판매수량','sum'),매출액=('매출액',lambda s:s.sum(min_count=1)))

def weekly_revenue(df:pd.DataFrame) -> pd.DataFrame:
    z = daily_summary(df).set_index('날짜')
    return z.resample('W-SUN').agg({'판매수량':'sum','매출액':lambda s:s.sum(min_count=1)}).reset_index()

def weekday_revenue(df:pd.DataFrame) -> pd.DataFrame:
    z = daily_summary(df)
    z = z[z['매출액'].notna()].copy()
    z['weekday'] = z['날짜'].dt.weekday
    return z.groupby('weekday',as_index=False)['매출액'].mean().set_index('weekday').reindex(range(7)).reset_index().assign(요일=['월','화','수','목','금','토','일'])

def menu_summary(df:pd.DataFrame) -> pd.DataFrame:
    z = df.groupby('메뉴명',as_index=False).agg(판매수량=('판매수량','sum'),매출액=('매출액',lambda s:s.sum(min_count=1)))
    z['판매비중(%)'] = z['판매수량'] / max(1,z['판매수량'].sum()) * 100
    return z.sort_values('판매수량',ascending=False)

def _feature(v:list[float],date,menu_idx:int) -> list[float]:
    a=np.asarray(v,dtype=float)
    same=np.array([a[-k] for k in (7,14,21,28) if len(a)>=k],dtype=float)
    roll7=float(a[-7:].mean())
    prev7=float(a[-14:-7].mean()) if len(a)>=14 else roll7
    return [float(menu_idx), float(date.weekday()),float(date.month),float(date.dayofyear),
            float(date.weekday()>=5),float(a[-1]),float(a[-7]),float(a[-14]),
            roll7,float(a[-14:].mean()),float(same.mean()),roll7-prev7]

def _rule(v:list[float]) -> float:
    a=np.asarray(v,dtype=float)
    same=[a[-k] for k in (7,14,21,28) if len(a)>=k]
    return max(0,float(0.70*np.mean(same)+0.30*np.mean(a[-7:]))) if same else max(0,float(a[-7:].mean()))

@dataclass
class ForecastResult:
    daily:pd.DataFrame
    scores:pd.DataFrame
    chosen:str
    note:str
    span_days:int


def _observed_weekday_rule(history:pd.Series, when:pd.Timestamp) -> float:
    """Baseline from recorded store-open dates only; unrecorded days are never zero-filled."""
    history=history.dropna().sort_index().astype(float)
    if history.empty:return 0.0
    recent=history.iloc[-14:]
    comparable=history[history.index.weekday==pd.Timestamp(when).weekday()].iloc[-4:]
    base=float(recent.mean())
    if len(comparable)>=2:
        est=0.70*float(comparable.mean())+0.30*base
    elif len(comparable)==1:
        est=0.50*float(comparable.mean())+0.50*base
    else:
        est=base
    return max(0.,est)


def predict(df:pd.DataFrame, days:int=7) -> ForecastResult:
    """Forecast 1–7 days after the *last recorded date* using only this data.

    Machine learning is used only for >=45 consecutive daily records; a
    weekday baseline is used otherwise without treating absent dates as zero.
    Scores, when available, use an ordered holdout of past observations.
    """
    df=df.copy(); days=int(np.clip(days,1,7))
    last=pd.Timestamp(df['날짜'].max()).normalize()
    first=pd.Timestamp(df['날짜'].min()).normalize()
    observed=pd.DatetimeIndex(sorted(pd.to_datetime(df['날짜']).unique()))
    span=int((last-first).days+1)
    if len(observed)<14 or span<14:
        raise ValueError('예측에는 서로 다른 날짜의 판매 기록이 최소 14일 필요합니다. 6~8주 이상의 기록을 권장합니다.')
    coverage=len(observed)/span
    # A menu not listed on an observed sales day is treated as zero sales that
    # day.  A whole missing day is never imputed, because it may be a closure.
    panel=(df.groupby(['날짜','메뉴명'])['판매수량'].sum()
             .unstack('메뉴명').reindex(observed).fillna(0))
    menus=panel.columns.tolist()
    scores=[]; chosen='요일별 과거 평균'; model=None

    can_fit_ml=(span>=45 and len(observed)==span)
    if can_fit_ml:
        values=panel.to_numpy(dtype=float)
        X=[]; y=[]; timestamps=[]; menu_ids=[]
        for i in range(28,span):
            for j in range(len(menus)):
                X.append(_feature(values[:i,j].tolist(),observed[i],j))
                y.append(values[i,j]);timestamps.append(i);menu_ids.append(j)
        X=np.asarray(X,float);y=np.asarray(y,float);timestamps=np.asarray(timestamps,int)
        holdout=max(7,min(21,span//5))
        cut=span-holdout
        train=timestamps<cut;test=~train
        if bool(train.any()) and bool(test.any()):
            rf=RandomForestRegressor(n_estimators=70,min_samples_leaf=3,max_depth=13,
                                     random_state=42,n_jobs=-1)
            rf.fit(X[train],y[train])
            rf_pred=np.maximum(0,rf.predict(X[test]))
            rule_pred=np.asarray([
                _rule(values[:int(t),int(j)].tolist())
                for t,j in zip(timestamps[test],np.asarray(menu_ids)[test])
            ])
            mae_rule=float(mean_absolute_error(y[test],rule_pred))
            mae_rf=float(mean_absolute_error(y[test],rf_pred))
            scores=[{'방식':'요일별 과거 평균(기준선)','MAE':round(mae_rule,2)},
                    {'방식':'랜덤포레스트(머신러닝)','MAE':round(mae_rf,2)}]
            if mae_rf<mae_rule:
                model=RandomForestRegressor(n_estimators=70,min_samples_leaf=3,max_depth=13,
                                            random_state=42,n_jobs=-1)
                model.fit(X,y)
                chosen='랜덤포레스트'
            note='연속된 날짜의 판매 기록을 시간 순서로 나누어 최근 기간의 다음 날 예측 오차(MAE)를 비교했습니다. 미래 여러 날의 예측 오차는 이보다 클 수 있습니다.'
        else:
            can_fit_ml=False

    if not can_fit_ml:
        # Score the weekday baseline using a small ordered holdout only when
        # there are enough *observed dates*.  Never fake a validation score.
        test_days=max(5,min(14,len(observed)//5))
        cut=max(14,len(observed)-test_days)
        actual=[]; forecast=[]
        for i in range(cut,len(observed)):
            for menu in menus:
                history=panel[menu].iloc[:i]
                actual.append(float(panel[menu].iloc[i]))
                forecast.append(_observed_weekday_rule(history,observed[i]))
        scores=[{'방식':'요일별 과거 평균(기본)','MAE':round(float(mean_absolute_error(actual,forecast)),2) if actual else np.nan}]
        note='자료가 짧거나 날짜가 연속적이지 않아 머신러닝 대신 기록된 영업일의 요일별 판매 패턴으로 추정했습니다. 6~8주 이상, 가급적 연속된 기록을 확보하면 검증에 도움이 됩니다.'

    # Project forward; previously predicted days are used only for multi-day
    # projections.  Unrecorded past dates never become zero or fake sales.
    future=[]
    if model is not None:
        histories={m:panel[m].to_list() for m in menus}
    else:
        histories={m:panel[m].copy() for m in menus}
    for step in range(1,days+1):
        when=last+pd.Timedelta(days=step)
        for j,menu in enumerate(menus):
            history=histories[menu]
            if model is not None:
                val=float(model.predict(np.asarray([_feature(history,when,j)]))[0])
                history.append(max(0.,val))
            else:
                val=_observed_weekday_rule(history,when)
                history.loc[when]=max(0.,val)
            future.append({'날짜':when,'요일':['월','화','수','목','금','토','일'][when.weekday()],
                           '메뉴명':menu,'예상판매량':int(round(max(0.,val)))})
    if coverage<1.0:
        note+=(f' 전체 {span}일 중 {len(observed)}일만 기록되었습니다 ({coverage:.0%}). '
               '기록 없는 날은 0건으로 대체하지 않았으며 휴무·누락 여부를 확인해야 합니다.')
    note+=' 영업하지 않는 미래 날짜, 기상, 품절 등은 자동으로 반영되지 않습니다.'
    return ForecastResult(pd.DataFrame(future),pd.DataFrame(scores),chosen,note,span)
