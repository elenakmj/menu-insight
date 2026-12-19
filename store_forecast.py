"""Uploaded-store weekly sales forecasts: parsing, validation, leakage-safe one-step evaluation.

No uploaded data is written to disk. Each prediction uses only sales from prior
weeks. Future forecasts cover exactly one week ahead; the optional buffer is
an operating assumption, NOT a learned optimal stock level.
"""
from __future__ import annotations

import io
from math import ceil

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error

ALIASES = {
    "date": ["날짜", "판매일", "판매일자", "주문일", "주문일자", "일자", "date", "order_date", "sale_date"],
    "menu": ["메뉴", "메뉴명", "상품", "상품명", "품목", "menu", "item", "product"],
    "quantity": ["판매수량", "주문수량", "수량", "판매량", "주문량", "quantity", "qty", "units", "num_orders"],
    "store": ["매장", "매장명", "가게", "지점", "지점명", "store", "branch", "shop"],
    "price": ["판매단가", "단가", "판매가격", "상품단가", "unit_price", "price", "selling_price"],
    "revenue": ["매출액", "판매금액", "거래금액", "매출", "sales", "revenue", "amount"],
}
REQUIRED = ("date", "menu", "quantity")
FEATURES = ["group_code", "lag_1", "lag_2", "lag_3", "lag_4", "mean_4", "std_4", "trend_4", "week_sin", "week_cos"]


def guess_column(columns, semantic):
    known = {str(c).strip().lower(): c for c in columns}
    for alias in ALIASES[semantic]:
        if alias.lower() in known:
            return known[alias.lower()]
    return None


def read_uploaded(content: bytes, filename: str) -> pd.DataFrame:
    """Read ordinary CSV/Excel sales rows. No network and no disk write."""
    if len(content) > 18 * 1024 * 1024:
        raise ValueError("업로드 파일은 18MB 이하만 지원합니다. 큰 파일은 기간을 나누어 저장해 주세요.")
    if filename.lower().endswith(".xlsx"):
        return pd.read_excel(io.BytesIO(content), engine="openpyxl")
    if filename.lower().endswith(".csv"):
        for encoding in ("utf-8-sig", "cp949", "utf-8"):
            try:
                return pd.read_csv(io.BytesIO(content), encoding=encoding)
            except UnicodeDecodeError:
                continue
        raise ValueError("CSV 한글 인코딩을 읽지 못했습니다. UTF-8 CSV로 다시 저장해 주세요.")
    raise ValueError("CSV 또는 XLSX 파일을 업로드해 주세요.")


def normalize_sales(raw: pd.DataFrame, mapping: dict[str, str | None]) -> tuple[pd.DataFrame, dict]:
    """Validate columns; return dated item sales with optional monetary fields."""
    if raw.empty:
        raise ValueError("파일에 데이터가 없습니다.")
    if len(raw) > 280_000:
        raise ValueError("업로드 데이터가 28만 행을 초과합니다. 기간을 줄여 업로드해 주세요.")
    for need in REQUIRED:
        if not mapping.get(need) or mapping[need] not in raw.columns:
            raise ValueError(f"'{need}'에 해당하는 열을 지정해 주세요.")
    if len({mapping[x] for x in REQUIRED}) != 3:
        raise ValueError("날짜·메뉴·판매수량 열은 서로 다른 열이어야 합니다.")
    selected = [mapping.get(k) for k in ("store", "price", "revenue") if mapping.get(k)]
    if len(set([mapping[x] for x in REQUIRED] + selected)) != 3 + len(selected):
        raise ValueError("각 입력 항목은 서로 다른 열로 지정해 주세요.")
    result = pd.DataFrame({
        "date": pd.to_datetime(raw[mapping["date"]], errors="coerce"),
        "menu": raw[mapping["menu"]].astype("string").str.strip(),
        "quantity": pd.to_numeric(raw[mapping["quantity"]].astype(str).str.replace(",", "", regex=False), errors="coerce"),
    })
    if mapping.get("store"):
        result["store"] = raw[mapping["store"]].astype("string").str.strip()
    else:
        result["store"] = "기본 매장"
    invalid = result["date"].isna() | result["quantity"].isna() | result["menu"].isna() | result["store"].isna()
    invalid |= result["menu"].eq("").fillna(True) | result["store"].eq("").fillna(True)
    invalid |= ~np.isfinite(result["quantity"].fillna(0))
    if mapping.get("price"):
        result["unit_price"] = pd.to_numeric(raw[mapping["price"]].astype(str).str.replace(",", "", regex=False), errors="coerce")
    else:
        result["unit_price"] = np.nan
    if mapping.get("revenue"):
        result["revenue"] = pd.to_numeric(raw[mapping["revenue"]].astype(str).str.replace(",", "", regex=False), errors="coerce")
    else:
        result["revenue"] = result["unit_price"] * result["quantity"]
    bad_monetary = result["unit_price"].lt(0).fillna(False) | result["revenue"].lt(0).fillna(False)
    if bad_monetary.any():
        raise ValueError(f"음수 가격 또는 매출액이 {int(bad_monetary.sum())}행 있습니다. 데이터를 확인해 주세요.")
    negative = result["quantity"].lt(0).fillna(False)
    if negative.any():
        raise ValueError(f"음수 판매수량이 {int(negative.sum())}행 있습니다. 반품은 별도 처리한 순판매량으로 수정해 주세요.")
    removed = int(invalid.sum())
    result = result.loc[~invalid].copy()
    if result.empty:
        raise ValueError("올바른 날짜·메뉴·수량을 가진 행이 없습니다.")
    result["menu"] = result["menu"].astype(str)
    result["store"] = result["store"].astype(str)
    result["quantity"] = result["quantity"].astype(float)
    report = {"rows_in": len(raw), "rows_valid": len(result), "rows_removed": removed,
              "money_rows": int(result["revenue"].notna().sum()),
              "max_date": result["date"].max(), "min_date": result["date"].min()}
    return result, report


def prepare_weekly(sales: pd.DataFrame, drop_last_week: bool) -> tuple[pd.DataFrame, dict]:
    """Fill missing within-group calendar weeks with zero (documented assumption)."""
    frame = sales.copy()
    frame["week_start"] = frame["date"].dt.to_period("W-SUN").dt.start_time
    last_w = frame["week_start"].max()
    if drop_last_week:
        frame = frame.loc[frame["week_start"] < last_w]
    if frame.empty:
        raise ValueError("마지막 주를 제외하고 나면 분석할 판매 기록이 없습니다.")
    end = frame["week_start"].max()
    agg = frame.groupby(["store", "menu", "week_start"], as_index=False, observed=True)["quantity"].sum()
    records = []
    missing = 0
    for (shop, menu), sub in agg.groupby(["store", "menu"], sort=False):
        weeks = pd.date_range(sub["week_start"].min(), end, freq="W-MON")
        present = sub.set_index("week_start")["quantity"]
        padded = present.reindex(weeks)
        missing += int(padded.isna().sum())
        records.append(pd.DataFrame({"store": shop, "menu": menu, "week_start": weeks,
                                     "quantity": padded.fillna(0).to_numpy(dtype=float)}))
    weekly = pd.concat(records, ignore_index=True).sort_values(["store", "menu", "week_start"]).reset_index(drop=True)
    weekly["group"] = weekly["store"] + "｜" + weekly["menu"]
    return weekly, {"imputed_weeks": missing, "last_week": end,
                    "groups": int(weekly["group"].nunique()), "weeks": int(weekly["week_start"].nunique())}


def _rows_with_features(weekly: pd.DataFrame, group_codes: dict[str, int]) -> pd.DataFrame:
    frames = []
    for name, g in weekly.groupby("group", sort=False):
        g = g.sort_values("week_start").copy()
        q = g["quantity"].to_numpy(dtype=float)
        code = group_codes[name]
        for idx in range(4, len(g)):
            past = q[idx - 4:idx]
            w = pd.Timestamp(g.iloc[idx]["week_start"])
            wn = int(w.isocalendar().week)
            frames.append({"group": name, "week_start": w, "y": float(q[idx]),
                           "group_code": code, "lag_1": q[idx-1], "lag_2": q[idx-2],
                           "lag_3": q[idx-3], "lag_4": q[idx-4],
                           "mean_4": past.mean(), "std_4": past.std(),
                           "trend_4": (q[idx-1] + q[idx-2] - q[idx-3] - q[idx-4]) / 2,
                           "week_sin": np.sin(2*np.pi*wn/52.18),
                           "week_cos": np.cos(2*np.pi*wn/52.18)})
    return pd.DataFrame(frames)


def _prediction_features(weekly: pd.DataFrame, codes: dict[str, int]) -> pd.DataFrame:
    rows = []
    for name, g in weekly.groupby("group", sort=False):
        g = g.sort_values("week_start")
        q = g["quantity"].to_numpy(dtype=float)
        if len(q) < 4:
            continue
        next_week = pd.Timestamp(g["week_start"].max()) + pd.Timedelta(days=7)
        wn = int(next_week.isocalendar().week)
        past = q[-4:]
        rows.append({"group": name, "store": str(g["store"].iloc[0]),
                     "menu": str(g["menu"].iloc[0]), "week_start": next_week,
                     "num_weeks": len(q), "group_code": codes[name], "lag_1": q[-1],
                     "lag_2": q[-2], "lag_3": q[-3], "lag_4": q[-4],
                     "mean_4": past.mean(), "std_4": past.std(),
                     "trend_4": (q[-1] + q[-2] - q[-3] - q[-4]) / 2,
                     "week_sin": np.sin(2*np.pi*wn/52.18),
                     "week_cos": np.cos(2*np.pi*wn/52.18)})
    return pd.DataFrame(rows)


def _metrics(y, pred) -> dict[str, float]:
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    return {"MAE": float(mean_absolute_error(y, pred)),
            "WAPE (%)": 100.0*float(np.abs(y-pred).sum())/max(1.0,float(y.sum()))}


def _models():
    return {
        "랜덤 포레스트": RandomForestRegressor(n_estimators=75, max_depth=10,
                                               min_samples_leaf=2, max_features=0.9,
                                               random_state=42, n_jobs=2),
        "히스토그램 부스팅": HistGradientBoostingRegressor(max_iter=100,
                                max_leaf_nodes=20, learning_rate=0.075,
                                min_samples_leaf=8, random_state=42),
    }


def fit_and_predict(weekly: pd.DataFrame) -> dict:
    """Compare strictly time-held-out one-step predictions; then fit on full history.

    4-week moving average is the fallback and a competitive baseline. No claims
    of real-world benefit or guaranteed stock reductions are implied.
    """
    if weekly.empty:
        raise ValueError("학습할 주간 데이터가 없습니다.")
    codes = {v: i for i, v in enumerate(sorted(weekly["group"].unique().tolist()))}
    future = _prediction_features(weekly, codes)
    if future.empty:
        raise ValueError("예측하려면 메뉴별로 적어도 4주간의 판매 기록이 필요합니다.")
    rows = _rows_with_features(weekly, codes)
    last_week = weekly["week_start"].max()
    all_weeks = sorted(weekly["week_start"].unique())
    result = {"future_week_start": pd.Timestamp(last_week) + pd.Timedelta(days=7),
              "model": "최근 4주 평균", "metrics": [], "validation_weeks": 0,
              "fallback_groups": [], "ml_available": False, "rows_train": 0, "rows_validation": 0,
              "note": ""}
    # Every group with 4+ weeks can receive a simple baseline estimate.
    future["predicted"] = future["mean_4"].clip(lower=0.0)
    future["prediction_method"] = "최근 4주 평균"
    eligible = set(weekly.groupby("group").size().loc[lambda s: s >= 12].index.tolist())
    if len(all_weeks) >= 16 and not rows.empty:
        n_test = max(2, min(6, round(len(all_weeks)*0.2)))
        cutoff = pd.Timestamp(all_weeks[-n_test])
        tr = rows.loc[(rows["week_start"] < cutoff) & (rows["group"].isin(eligible))]
        val = rows.loc[(rows["week_start"] >= cutoff) & (rows["group"].isin(eligible))]
        if len(tr) >= 35 and len(val) >= 5 and tr["week_start"].nunique() >= 8:
            result["validation_weeks"] = n_test
            result["rows_train"] = len(tr)
            result["rows_validation"] = len(val)
            yy = val["y"].to_numpy()
            baseline = val["mean_4"].to_numpy()
            result["metrics"].append({"모델": "최근 4주 평균", **_metrics(yy, baseline)})
            fitted = {}
            for name, model in _models().items():
                model.fit(tr[FEATURES], tr["y"])
                preds = np.maximum(0, model.predict(val[FEATURES]))
                result["metrics"].append({"모델": name, **_metrics(yy, preds)})
                fitted[name] = model
            # Use the method with the lowest holdout MAE; baseline is permitted to win.
            winner = min(result["metrics"], key=lambda r: r["MAE"])["모델"]
            result["model"] = winner
            result["ml_available"] = True
            if winner != "최근 4주 평균":
                final = _models()[winner]
                full = rows.loc[rows["group"].isin(eligible)]
                final.fit(full[FEATURES], full["y"])
                use_ml = future["group"].isin(eligible)
                if use_ml.any():
                    future.loc[use_ml, "predicted"] = np.maximum(0, final.predict(future.loc[use_ml, FEATURES]))
                    future.loc[use_ml, "prediction_method"] = winner
            else:
                result["note"] = "검증 기간에는 최근 4주 평균이 머신러닝보다 정확해 기준 예측을 채택했습니다."
    result["fallback_groups"] = sorted(future.loc[future["prediction_method"] == "최근 4주 평균", "group"].tolist())
    result["forecast"] = future[["store", "menu", "group", "num_weeks", "week_start", "predicted", "prediction_method"]].copy()
    return result


def demo_store_csv() -> bytes:
    """Invented daily restaurant records with prices. For UI demonstration only."""
    gen = np.random.default_rng(19)
    rows = []
    start = pd.Timestamp("2025-03-03")
    menus = [
        ("김치볶음밥", 25, 9500), ("치즈돈가스", 20, 11500),
        ("제육덮밥", 18, 10000), ("크림파스타", 16, 13500),
        ("치킨샐러드", 13, 9800), ("우동", 15, 9000),
    ]
    weekday = [0.98, 0.94, 0.98, 1.03, 1.12, 1.36, 1.21]
    for n in range(35):
        for day in range(7):
            d = start + pd.Timedelta(weeks=n, days=day)
            for menu, baseline, unit in menus:
                trending = 1 + n * 0.003
                base = baseline * weekday[day] * trending
                qty = int(max(0, round(base + 3*np.sin(2*np.pi*n/12) + gen.normal(0, 3))))
                rows.append({"날짜": d.strftime("%Y-%m-%d"), "메뉴명": menu,
                             "판매수량": qty, "판매단가": unit, "매장명": "샘플 음식점"})
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8-sig")
