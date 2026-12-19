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


def predict(df:pd.DataFrame, days:int=7) -> ForecastResult:
    """Make the next 1–7 days of menu forecasts using only the supplied dataset.

    A chronological holdout compares a random forest against a weekday-average baseline.
    If the RF does not improve holdout MAE, the baseline is used.
    """
    df=df.copy(); days=int(np.clip(days,1,7))
    end=pd.Timestamp(df['날짜'].max()); start=pd.Timestamp(df['날짜'].min())
    span=(end-start).days+1
    if span<14: raise ValueError('일별 예측에는 14일 이상 판매 기록이 필요합니다. 6~8주 이상을 권장합니다.')
    # Zero sales for a menu on a date are assumed only if some other sales are recorded that day.
    active=set(pd.to_datetime(df['날짜']).tolist())
    full=pd.date_range(start,end,freq='D')
    coverage=len(active)/len(full)
    # Keep a contiguous timeline. Missing full-store dates remain NaN rather than silently zero.
    bymenu=df.groupby(['날짜','메뉴명'])['판매수량'].sum().unstack('메뉴명').reindex(full)
    bymenu.loc[bymenu.index.isin(list(active))] = bymenu.loc[bymenu.index.isin(list(active))].fillna(0)
    if bymenu.isna().any().any():
        # Nearby-known values are used only as an approximation for continuity of lags.
        bymenu=bymenu.ffill().bfill()
    menus=bymenu.columns.tolist()
    values=bymenu.to_numpy(dtype=float)
    X=[]; y=[]; times=[]
    for i in range(28,len(full)):
        for j in range(len(menus)):
            v=values[:i,j].tolist()
            X.append(_feature(v,full[i],j)); y.append(values[i,j]); times.append(i)
    if len(full)<45 or len(X)<60:
        fitted=None; score_df=pd.DataFrame([{'방식':'요일별 과거 평균(기본)','MAE':np.nan}]); chosen='요일별 과거 평균'
        note='자료가 짧아 머신러닝 대신 최근 같은 요일의 평균으로 예측했습니다. 6~8주 이상의 일별 기록을 권장합니다.'
    else:
        X=np.array(X);y=np.array(y);times=np.array(times)
        cut=len(full)-max(7,min(21,len(full)//5))
        train=times<cut;test=~train
        model=RandomForestRegressor(n_estimators=70,min_samples_leaf=3,max_depth=13,random_state=42,n_jobs=-1)
        model.fit(X[train],y[train])
        p=np.maximum(0,model.predict(X[test]))
        true=y[test]
        baseline=[]
        for i,j in [(i,j) for i in range(cut,len(full)) for j in range(len(menus))]:
            baseline.append(_rule(values[:i,j].tolist()))
        baseline=np.asarray(baseline,dtype=float)
        # Each holdout row uses actual past known sales; this is next-day, not 7-day multi-step validation.
        ae_model=float(mean_absolute_error(true,p));ae_rule=float(mean_absolute_error(true,baseline))
        score_df=pd.DataFrame([{'방식':'요일별 과거 평균(기준선)','MAE':ae_rule}, {'방식':'랜덤포레스트(머신러닝)','MAE':ae_model}])
        if ae_model<ae_rule:
            fitted=RandomForestRegressor(n_estimators=70,min_samples_leaf=3,max_depth=13,random_state=42,n_jobs=-1)
            fitted.fit(X,y);chosen='랜덤포레스트'
        else: fitted=None;chosen='요일별 과거 평균'
        note='최근 기간의 다음 날 판매량을 기준으로 두 방식을 검증했고, 평균 오차(MAE)가 더 작은 방법을 선택했습니다. 7일 예측은 반복 추정이므로 오차가 커질 수 있습니다.'
    history={menu:bymenu[menu].to_list() for menu in menus}
    last_date=end
    rows=[]
    for k in range(1,days+1):
        next_date=last_date+pd.Timedelta(days=k)
        for j,menu in enumerate(menus):
            h=history[menu]
            estimate = float(fitted.predict(np.asarray([_feature(h,next_date,j)]))[0]) if fitted is not None else _rule(h)
            estimate=max(0,estimate)
            rows.append({'날짜':next_date,'요일':['월','화','수','목','금','토','일'][next_date.weekday()],
                         '메뉴명':menu,'예상판매량':int(round(estimate))})
            h.append(estimate)
    daily=pd.DataFrame(rows)
    if coverage < .85: note += f' 전체 날짜 중 실제 기록이 있는 날의 비율이 {coverage:.0%}이므로 휴무·누락 데이터를 구분할 필요가 있습니다.'
    return ForecastResult(daily,score_df,chosen,note,span)
