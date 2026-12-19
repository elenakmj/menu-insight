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

@dataclass
class ForecastResult:
    daily: pd.DataFrame
    scores: pd.DataFrame
    chosen: str
    note: str
    span_days: int


def _weekday_baseline(history: pd.Series, target_date: pd.Timestamp) -> float:
    """A simple, explainable forecast, using only genuinely recorded days.

    Never infer zero sales from a missing calendar day; absence might mean
    closure or an incomplete record.
    """
    hist = history.dropna().sort_index().astype(float)
    if hist.empty:
        return 0.0
    recent = hist.iloc[-14:]
    relevant = hist[hist.index.weekday == pd.Timestamp(target_date).weekday()].iloc[-4:]
    short_mean = float(recent.mean())
    if len(relevant) >= 2:
        estimate = 0.7 * float(relevant.mean()) + 0.3 * short_mean
    elif len(relevant) == 1:
        estimate = 0.5 * float(relevant.iloc[-1]) + 0.5 * short_mean
    else:
        estimate = short_mean
    return max(0.0, estimate)


def _ml_features(history: pd.Series, target_date: pd.Timestamp, menu_id: int, first_date: pd.Timestamp) -> list[float]:
    """Calendar-aware, causal features from *observed* previous store days.

    No calendar gap is silently filled with zero.  Lags refer to observed
    selling days and weekday matches refer to actual calendar weekdays.
    """
    hist = history.dropna().sort_index().astype(float)
    when = pd.Timestamp(target_date).normalize()
    recent = hist.iloc[-7:].to_numpy(dtype=float)
    recent14 = hist.iloc[-14:].to_numpy(dtype=float)
    previous7 = hist.iloc[-14:-7].to_numpy(dtype=float)
    recent28 = hist.iloc[-28:].to_numpy(dtype=float)
    same = hist[hist.index.weekday == when.weekday()].iloc[-4:].to_numpy(dtype=float)
    nearest = float(hist.iloc[-1])
    roll7 = float(recent.mean())
    roll14 = float(recent14.mean())
    same_avg = float(same.mean()) if len(same) else roll14
    same_last = float(same[-1]) if len(same) else roll14
    day_gap = int((when - hist.index.max()).days)
    dayofyear = when.dayofyear
    return [
        float(menu_id), float(when.weekday()), float(when.month),
        float(when.day), float(when.weekday() >= 5),
        float(np.sin(2 * np.pi * dayofyear / 365.25)),
        float(np.cos(2 * np.pi * dayofyear / 365.25)),
        float((when - first_date).days),
        float(np.clip(day_gap, 0, 366)),
        nearest, float(hist.iloc[-2]) if len(hist) > 1 else nearest,
        roll7, roll14, float(recent28.mean()),
        same_avg, same_last, float(len(same)),
        roll7 - float(previous7.mean()) if len(previous7) else 0.0,
        _weekday_baseline(hist, when),
    ]


def _wape(actual: np.ndarray, predicted: np.ndarray) -> float:
    denominator = float(np.sum(np.abs(actual)))
    if denominator <= 0:
        return np.nan
    return float(np.sum(np.abs(actual - predicted)) / denominator * 100)


def predict(df: pd.DataFrame, days: int = 7) -> ForecastResult:
    """Forecast after the last real date, using an honest ordered backtest.

    A month of sales uses an interpretable weekday baseline. With enough
    observed store days, compare a RandomForest against that baseline on
    the most recent, completely held-out *observed dates*. Features for
    each day depend only on earlier dates. Missing store-wide dates remain
    unknown, not made-up zero-revenue days.
    """
    days = int(np.clip(days, 1, 7))
    work = df.copy()
    work['날짜'] = pd.to_datetime(work['날짜']).dt.normalize()
    last = pd.Timestamp(work['날짜'].max()).normalize()
    first = pd.Timestamp(work['날짜'].min()).normalize()
    observed = pd.DatetimeIndex(sorted(work['날짜'].unique()))
    span = int((last - first).days + 1)
    n_obs = len(observed)
    if n_obs < 14:
        raise ValueError('수요 예측에는 판매 기록이 있는 날짜가 최소 14일 필요합니다. 가능하면 6~8주 이상을 확보해 주세요.')
    coverage = n_obs / span
    # No sale of a particular menu on an otherwise documented store day
    # means 0 of that menu. A completely undocumented date remains absent.
    panel = (work.groupby(['날짜', '메뉴명'])['판매수량'].sum()
             .unstack('메뉴명').reindex(observed).fillna(0).astype(float))
    menus = list(panel.columns)
    first_recorded = pd.Timestamp(observed[0])
    n_menus = len(menus)

    # Rolling-origin, one-step holdout: evaluate on the latest observed dates.
    # 1-year and 1-month datasets can then be compared on the same criterion,
    # without assuming data are complete calendar-day sequences.
    test_n = max(5, min(28, n_obs // 5))
    test_start = n_obs - test_n
    test_actual, test_baseline = [], []
    for t in range(test_start, n_obs):
        for menu in menus:
            history = panel[menu].iloc[:t]
            test_actual.append(float(panel[menu].iloc[t]))
            test_baseline.append(_weekday_baseline(history, observed[t]))
    test_actual = np.asarray(test_actual, dtype=float)
    test_baseline = np.asarray(test_baseline, dtype=float)
    scores = [{
        '방식': '요일별 과거 평균(기준선)',
        'MAE': round(float(mean_absolute_error(test_actual, test_baseline)), 2),
        'WAPE(%)': round(_wape(test_actual, test_baseline), 2),
        '검증일수': test_n,
    }]
    selected = '요일별 과거 평균'
    fitted_model = None
    test_rf = None

    can_train_ml = (
        n_obs >= 70 and span >= 90 and coverage >= 0.45
        and n_menus <= 200 and test_start >= 49
    )
    if can_train_ml:
        X, y, indexes = [], [], []
        # Build features only from earlier *recorded selling days*.
        for i in range(21, n_obs):
            date = observed[i]
            for menu_idx, menu in enumerate(menus):
                X.append(_ml_features(panel[menu].iloc[:i], date, menu_idx, first_recorded))
                y.append(float(panel[menu].iloc[i]))
                indexes.append(i)
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        indexes = np.asarray(indexes, dtype=int)
        train_mask = indexes < test_start
        test_mask = ~train_mask
        if train_mask.sum() and test_mask.sum():
            model = RandomForestRegressor(
                n_estimators=100, min_samples_leaf=3, max_depth=12,
                random_state=42, n_jobs=-1,
            )
            model.fit(X[train_mask], y[train_mask])
            test_rf = np.maximum(0.0, model.predict(X[test_mask]))
            rf_mae = float(mean_absolute_error(y[test_mask], test_rf))
            scores.append({
                '방식': '랜덤포레스트(머신러닝)',
                'MAE': round(rf_mae, 2),
                'WAPE(%)': round(_wape(y[test_mask], test_rf), 2),
                '검증일수': test_n,
            })
            # Only choose ML when it actually beats the simple rule on
            # held-out days. Otherwise keep the stronger baseline.
            baseline_mae = float(mean_absolute_error(test_actual, test_baseline))
            if rf_mae < baseline_mae:
                fitted_model = RandomForestRegressor(
                    n_estimators=100, min_samples_leaf=3, max_depth=12,
                    random_state=42, n_jobs=-1,
                )
                fitted_model.fit(X, y)
                selected = '랜덤포레스트'

    if can_train_ml:
        note = (
            f'날짜가 일부 빠져 있어도 기록된 영업일 {n_obs}일을 사용해 랜덤포레스트와 '
            f'요일별 평균을 비교했습니다. 최근 {test_n}개 기록일을 시간순 검증에 사용했고, '
            f'표의 MAE는 메뉴·일자별 평균 절대오차(개), WAPE는 검증 기간 실제 판매량 대비 총 절대오차 비율입니다. '
            f'더 나은 방식으로 다음 날을 예측했습니다.'
        )
    else:
        reason = '기록 날짜가 충분하지 않습니다' if n_obs < 70 else '날짜 간격 또는 기록 밀도가 불충분합니다'
        note = (
            f'{reason}. 머신러닝 학습 대신 실제 기록된 날의 요일별 과거 평균을 사용했습니다. '
            f'최근 {test_n}개 기록일에 대한 1일 후 예측 오차만 검증했습니다.'
        )

    # Forecast after the *last recorded* day. Recursive multi-day forecasts
    # use their own prior predictions, not missing-data zeros.
    histories = {menu: panel[menu].copy() for menu in menus}
    rows = []
    for day_number in range(1, days + 1):
        when = last + pd.Timedelta(days=day_number)
        for menu_idx, menu in enumerate(menus):
            hist = histories[menu]
            if fitted_model is None:
                estimate = _weekday_baseline(hist, when)
            else:
                feat = _ml_features(hist, when, menu_idx, first_recorded)
                estimate = float(fitted_model.predict(np.asarray([feat]))[0])
            estimate = max(0.0, estimate)
            histories[menu].loc[when] = estimate
            rows.append({
                '날짜': when,
                '요일': ['월', '화', '수', '목', '금', '토', '일'][when.weekday()],
                '메뉴명': menu,
                '예상판매량': int(np.floor(estimate + 0.5)),
            })

    if coverage < 1:
        note += (f' 분석 기간 총 {span}일 중 실제 기록은 {n_obs}일({coverage:.0%})입니다. '
                 '기록 없는 날짜는 0매출·휴무로 가정하지 않았으므로 누락 및 휴무 여부를 별도로 확인하세요.')
    note += (' 검증 성능은 과거에 실제 기록된 날짜의 1일 후 예측 기준으로, '
             '여러 날 앞 예측의 정확도를 보장하지 않습니다. '
             '향후 휴무·품절·날씨·행사와 실제 삶을 닭 수량 및 재고는 자동 반영되지 않습니다.')
    return ForecastResult(pd.DataFrame(rows), pd.DataFrame(scores), selected, note, span)
