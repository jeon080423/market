"""단기 스윙 실전 지표·필터 유틸리티 (pages/종목탐색.py 보조 모듈).

포함 기능
- 20일 이동평균선 이격도(%)
- 20일 평균 거래량 대비 당일 거래량 배수
- ATR(14) 및 ATR 비율(%), 권장 손절폭 참고값(2×ATR)
- 시장·최대 주가 필터, 더블 수급(외국인·기관 동시 순매수) 교집합
- 위험 배지(투자주의/투자경고/투자위험/관리종목/거래정지) 라벨링
- 일별 OHLCV 조회(네이버 증권 → FinanceDataReader → yfinance 순 폴백)

계산 함수는 Streamlit·네트워크에 의존하지 않으므로 단위 테스트에서 직접 검증한다.
"""
from __future__ import annotations

import datetime as _dt
import math
from typing import Optional

import pandas as pd
import requests

OHLCV_COLS = ["date", "open", "high", "low", "close", "volume"]

# 네이버 증권 sosok 코드 → 시장명
MARKET_LABELS = {"0": "KOSPI", "1": "KOSDAQ", "2": "KONEX"}
# 네이버 증권 marketAlertType → 시장경보명
ALERT_LABELS = {"01": "투자주의", "02": "투자경고", "03": "투자위험"}

# 단기과열종목은 네이버 증권 공개 API에 종목별 필드가 없어 '미확인'으로 표시한다.
OVERHEAT_UNKNOWN_LABEL = "미확인"

NAVER_MOBILE_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) "
        "AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148"
    ),
    "Referer": "https://m.stock.naver.com/",
}

_COL_ALIASES = {
    "date": "date",
    "datetime": "date",
    "localtradedat": "date",
    "일자": "date",
    "날짜": "date",
    "open": "open",
    "openprice": "open",
    "시가": "open",
    "high": "high",
    "highprice": "high",
    "고가": "high",
    "low": "low",
    "lowprice": "low",
    "저가": "low",
    "close": "close",
    "closeprice": "close",
    "종가": "close",
    "volume": "volume",
    "accumulatedtradingvolume": "volume",
    "거래량": "volume",
}


# ─────────────────────────────────────────────────────────────
# 값 변환 헬퍼
# ─────────────────────────────────────────────────────────────
def parse_price(value) -> Optional[float]:
    """'2,885' / 2885 / '28,250' 같은 가격 표기를 float로 변환한다 (실패 시 None)."""
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        v = float(value)
        if math.isnan(v) or math.isinf(v):
            return None
        return v
    s = str(value).strip().replace(",", "")
    if s in ("", "-", "--", "N/A", "None", "null", "nan"):
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return None


def is_true(value) -> bool:
    """bool / 'Y' / 'true' / 1 같은 참·거짓 표기를 안전하게 bool로 변환한다."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        return value.strip().lower() in ("true", "y", "yes", "1")
    return bool(value)


def _numeric(series) -> pd.Series:
    """콤마·공백·빈값을 정리한 뒤 숫자형으로 변환(실패는 NaN)."""
    s = pd.Series(series)
    if not pd.api.types.is_numeric_dtype(s):
        s = s.astype("string").str.replace(",", "", regex=False).str.strip()
        s = s.replace({"": pd.NA, "-": pd.NA, "<NA>": pd.NA, "None": pd.NA, "nan": pd.NA})
    return pd.to_numeric(s, errors="coerce")


# ─────────────────────────────────────────────────────────────
# 스윙 지표 계산
# ─────────────────────────────────────────────────────────────
def compute_true_range(high, low, close) -> pd.Series:
    """True Range = max(고가-저가, |고가-전일종가|, |저가-전일종가|). 첫 행은 고가-저가."""
    h = _numeric(high).reset_index(drop=True)
    l = _numeric(low).reset_index(drop=True)
    c = _numeric(close).reset_index(drop=True)
    prev_c = c.shift(1)
    tr = pd.concat(
        [(h - l).abs(), (h - prev_c).abs(), (l - prev_c).abs()], axis=1
    ).max(axis=1)
    return tr


def compute_atr(high, low, close, window: int = 14) -> Optional[float]:
    """Wilder 방식 ATR.

    초기 ATR은 TR 첫 window개의 단순평균, 이후 ATR_t = (ATR_{t-1}×(n-1) + TR_t) / n.
    데이터가 window개 미만이면 None.
    """
    if window < 1:
        return None
    tr = compute_true_range(high, low, close).dropna()
    if len(tr) < window:
        return None
    atr = float(tr.iloc[:window].mean())
    for value in tr.iloc[window:]:
        atr = (atr * (window - 1) + float(value)) / window
    return atr


def compute_ma_deviation(close, window: int = 20) -> Optional[float]:
    """최근 종가의 N일 단순이동평균 대비 이격도(%).

    (최근 종가 ÷ N일 이동평균 − 1) × 100. 양수면 이동평균 위(이격 과열),
    음수면 이동평균 아래(약세). 데이터가 window개 미만이면 None.
    """
    if window < 1:
        return None
    c = _numeric(close).dropna().reset_index(drop=True)
    if len(c) < window:
        return None
    ma = c.iloc[-window:].mean()
    if pd.isna(ma) or ma <= 0:
        return None
    return float((float(c.iloc[-1]) / float(ma) - 1.0) * 100.0)


def compute_volume_ratio(volume, window: int = 20) -> Optional[float]:
    """당일 거래량 ÷ 직전 N거래일 평균 거래량(당일 제외) 배수.

    예) 직전 20거래일 평균이 100만 주이고 당일이 250만 주면 2.5(배).
    """
    if window < 1:
        return None
    v = _numeric(volume).reset_index(drop=True)
    if len(v) < window + 1:
        return None
    today = v.iloc[-1]
    base = v.iloc[-(window + 1):-1].mean()
    if pd.isna(today) or pd.isna(base) or base <= 0:
        return None
    return float(today) / float(base)


def classify_ma_deviation(dev: Optional[float]) -> str:
    """20일선 이격도(%) → 진입 자리 판정 문구."""
    if dev is None:
        return "확인불가"
    if dev >= 15.0:
        return "과열(추격 주의)"
    if dev >= 7.0:
        return "단기 과열 주의"
    if dev >= 3.0:
        return "20일선 상회(추세 순항)"
    if dev > -3.0:
        return "눌림목·균형(20일선 부근)"
    return "20일선 하회(약세)"


def classify_volume_ratio(ratio: Optional[float]) -> str:
    """20일 평균 대비 거래량 배수 → 거래량 판정 문구."""
    if ratio is None:
        return "확인불가"
    if ratio >= 3.0:
        return "폭증(3배↑)"
    if ratio >= 1.5:
        return "급증(1.5배↑)"
    if ratio >= 0.7:
        return "평균 수준"
    return "거래 위축"


def classify_atr_pct(atr_pct: Optional[float]) -> str:
    """ATR(14) 비율(%) → 변동성 판정 문구."""
    if atr_pct is None:
        return "확인불가"
    if atr_pct >= 8.0:
        return "변동성 매우 큼"
    if atr_pct >= 4.0:
        return "변동성 큼"
    if atr_pct >= 2.0:
        return "보통"
    return "낮음"


def normalize_ohlcv(df: pd.DataFrame) -> pd.DataFrame:
    """다양한 컬럼명/인덱스를 [date, open, high, low, close, volume] 오름차순으로 통일."""
    if df is None or len(df) == 0:
        return pd.DataFrame(columns=OHLCV_COLS)
    d = pd.DataFrame(df).copy()
    if isinstance(d.columns, pd.MultiIndex):
        d.columns = [str(c[0]) for c in d.columns]
    if not isinstance(d.index, pd.RangeIndex):
        d = d.reset_index()
    rename_map = {}
    for col in d.columns:
        key = str(col).strip().lower()
        if key in _COL_ALIASES:
            rename_map[col] = _COL_ALIASES[key]
    d = d.rename(columns=rename_map)
    for col in OHLCV_COLS:
        if col not in d.columns:
            d[col] = pd.NA
    d = d[OHLCV_COLS].copy()
    for col in ("open", "high", "low", "close", "volume"):
        d[col] = _numeric(d[col])
    d["date"] = pd.to_datetime(d["date"], errors="coerce")
    if d["date"].notna().any():
        d = d.sort_values("date", na_position="first").reset_index(drop=True)
    else:
        d = d.reset_index(drop=True)
    return d


def compute_swing_metrics(df: pd.DataFrame) -> dict:
    """OHLCV DataFrame → 스윙 지표 딕셔너리.

    반환 키: available, reason, date, price, ma20, ma20_dev_pct, vol_ratio,
    atr14, atr_pct, stop_2atr_price, stop_2atr_pct, ma_signal, vol_signal, atr_signal
    """
    result = {
        "available": False,
        "reason": "",
        "date": "",
        "price": None,
        "ma20": None,
        "ma20_dev_pct": None,
        "vol_ratio": None,
        "atr14": None,
        "atr_pct": None,
        "stop_2atr_price": None,
        "stop_2atr_pct": None,
        "ma_signal": "확인불가",
        "vol_signal": "확인불가",
        "atr_signal": "확인불가",
    }
    d = normalize_ohlcv(df).dropna(subset=["close"])
    if d.empty:
        result["reason"] = "가격 데이터 없음"
        return result
    if len(d) < 21:
        result["reason"] = f"거래일 데이터 부족({len(d)}일 < 21일)"
        return result

    close = d["close"]
    price = float(close.iloc[-1])
    ma20 = float(close.iloc[-20:].mean())
    dev = compute_ma_deviation(close, 20)
    vol_ratio = compute_volume_ratio(d["volume"], 20)
    atr = compute_atr(d["high"], d["low"], close, 14)
    atr_pct = (atr / price * 100.0) if (atr is not None and price > 0) else None
    stop_price = (price - 2.0 * atr) if atr is not None else None
    stop_pct = (atr_pct * 2.0) if atr_pct is not None else None

    last_date = d["date"].iloc[-1]
    result.update({
        "available": True,
        "reason": "",
        "date": "" if pd.isna(last_date) else pd.Timestamp(last_date).strftime("%Y-%m-%d"),
        "price": price,
        "ma20": ma20,
        "ma20_dev_pct": dev,
        "vol_ratio": vol_ratio,
        "atr14": atr,
        "atr_pct": atr_pct,
        "stop_2atr_price": stop_price,
        "stop_2atr_pct": stop_pct,
        "ma_signal": classify_ma_deviation(dev),
        "vol_signal": classify_volume_ratio(vol_ratio),
        "atr_signal": classify_atr_pct(atr_pct),
    })
    return result


# ─────────────────────────────────────────────────────────────
# 필터 · 더블 수급
# ─────────────────────────────────────────────────────────────
def filter_by_market(df: pd.DataFrame, market: str = "전체") -> pd.DataFrame:
    """'_시장' 컬럼 기준 시장 필터. market이 None/'전체'면 복사본 그대로 반환."""
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    if out.empty or market in (None, "", "전체"):
        return out
    if "_시장" not in out.columns:
        return out
    return out[out["_시장"] == market].copy()


def filter_by_max_price(df: pd.DataFrame, max_price: Optional[float]) -> pd.DataFrame:
    """현재가가 max_price 이하인 종목만 남긴다. max_price가 None/0 이하면 전체 유지."""
    if df is None:
        return pd.DataFrame()
    out = df.copy()
    if out.empty or max_price is None:
        return out
    try:
        limit = float(max_price)
    except (TypeError, ValueError):
        return out
    if limit <= 0:
        return out
    if "_현재가" in out.columns:
        prices = pd.to_numeric(out["_현재가"], errors="coerce")
    elif "현재가" in out.columns:
        prices = out["현재가"].map(parse_price)
    else:
        return out
    return out[prices.notna() & (prices <= limit)].copy()


_DOUBLE_COLS = [
    "순위", "종목명", "티커", "시장", "현재가", "등락률", "외국인순위", "기관순위",
    "_시장", "_현재가", "_경보코드", "_거래정지", "_거래불가",
]


def find_double_supply(
    df_foreign: Optional[pd.DataFrame],
    df_institution: Optional[pd.DataFrame],
    market: str = "전체",
    top_n: Optional[int] = None,
) -> pd.DataFrame:
    """외국인·기관 순매수 목록의 교집합(더블 수급) 종목.

    - 두 목록 모두 '티커' 컬럼이 필요하다.
    - 정렬: 외국인 순위 + 기관 순위 합이 작은 순(양쪽 모두 상위권인 종목 우선).
    """
    empty = pd.DataFrame(columns=_DOUBLE_COLS)
    if df_foreign is None or df_institution is None:
        return empty
    if len(df_foreign) == 0 or len(df_institution) == 0:
        return empty
    if "티커" not in df_foreign.columns or "티커" not in df_institution.columns:
        return empty

    f = filter_by_market(df_foreign, market)
    ins = filter_by_market(df_institution, market)
    if f.empty or ins.empty:
        return empty

    ins_by_code = {}
    for _, row in ins.iterrows():
        ins_by_code[str(row["티커"])] = row

    rows = []
    for _, row in f.iterrows():
        code = str(row["티커"])
        if code not in ins_by_code:
            continue
        other = ins_by_code[code]
        price_num = row.get("_현재가")
        if price_num is None or (isinstance(price_num, float) and pd.isna(price_num)):
            price_num = parse_price(row.get("현재가"))
        rows.append({
            "종목명": row.get("종목명", ""),
            "티커": code,
            "시장": row.get("_시장", other.get("_시장", "")),
            "현재가": row.get("현재가", ""),
            "등락률": row.get("등락률", row.get("등락", "")),
            "외국인순위": row.get("순위", ""),
            "기관순위": other.get("순위", ""),
            "_시장": row.get("_시장", other.get("_시장", "")),
            "_현재가": price_num,
            "_경보코드": str(row.get("_경보코드") or "00"),
            "_거래정지": is_true(row.get("_거래정지", False)),
            "_거래불가": is_true(row.get("_거래불가", False)),
        })
    if not rows:
        return empty

    out = pd.DataFrame(rows)

    def _rank_num(value) -> float:
        num = parse_price(value)
        return 9999.0 if num is None else num

    out["_정렬"] = out["외국인순위"].map(_rank_num) + out["기관순위"].map(_rank_num)
    out = out.sort_values(["_정렬", "외국인순위"]).drop(columns=["_정렬"]).reset_index(drop=True)
    out["순위"] = [str(i + 1) for i in range(len(out))]
    if top_n is not None and top_n > 0:
        out = out.head(int(top_n)).reset_index(drop=True)
    return out[_DOUBLE_COLS]


# ─────────────────────────────────────────────────────────────
# 위험 배지
# ─────────────────────────────────────────────────────────────
def build_status_sets(
    caution=None,
    warning=None,
    danger=None,
    management=None,
    halt=None,
) -> dict:
    """종목코드 목록(또는 DataFrame의 '티커' 컬럼)을 set 딕셔너리로 정리."""
    def _to_set(values) -> set:
        if values is None:
            return set()
        if isinstance(values, pd.DataFrame):
            if "티커" in values.columns:
                return {str(v) for v in values["티커"].tolist()}
            return set()
        return {str(v) for v in values}

    return {
        "caution": _to_set(caution),
        "warning": _to_set(warning),
        "danger": _to_set(danger),
        "management": _to_set(management),
        "halt": _to_set(halt),
    }


def risk_badge_labels(
    ticker,
    status_sets: Optional[dict],
    item_alert_code: str = "00",
    item_halt: bool = False,
    item_untradable: bool = False,
) -> list:
    """종목의 위험 배지 라벨 목록(복수 가능).

    - status_sets가 None(일괄 조회 실패)이면 빈 목록을 돌려준다. 호출부에서 '미확인'으로 표시할 것.
    - 시장경보는 투자위험 > 투자경고 > 투자주의 순으로 가장 강한 단계 하나만 표시한다.
    """
    if status_sets is None:
        return []
    code = str(ticker)
    alert = str(item_alert_code or "00")
    labels = []
    if code in status_sets.get("danger", set()) or alert == "03":
        labels.append(ALERT_LABELS["03"])
    elif code in status_sets.get("warning", set()) or alert == "02":
        labels.append(ALERT_LABELS["02"])
    elif code in status_sets.get("caution", set()) or alert == "01":
        labels.append(ALERT_LABELS["01"])
    if code in status_sets.get("management", set()):
        labels.append("관리종목")
    if code in status_sets.get("halt", set()) or is_true(item_halt):
        labels.append("거래정지")
    elif is_true(item_untradable):
        labels.append("거래불가")
    return labels


def risk_badge_text(
    ticker,
    status_sets: Optional[dict],
    item_alert_code: str = "00",
    item_halt: bool = False,
    item_untradable: bool = False,
) -> str:
    """표시용 위험 배지 문자열. status_sets가 None이면 '미확인', 해당 없음은 '이상 없음'."""
    if status_sets is None:
        return "미확인"
    labels = risk_badge_labels(ticker, status_sets, item_alert_code, item_halt, item_untradable)
    return "·".join(labels) if labels else "이상 없음"


# ─────────────────────────────────────────────────────────────
# 일별 OHLCV 조회 (네이버 → FinanceDataReader → yfinance)
# ─────────────────────────────────────────────────────────────
def fetch_naver_daily_ohlcv(ticker: str, page_size: int = 60, timeout: float = 8.0) -> pd.DataFrame:
    """네이버 증권 모바일 API에서 일별 OHLCV 조회.

    반환: [date, open, high, low, close, volume] 오름차순.
    pageSize 최대 60(초과 시 HTTP 400).
    """
    size = max(1, min(int(page_size), 60))
    res = requests.get(
        f"https://m.stock.naver.com/api/stock/{ticker}/price",
        params={"pageSize": size},
        headers=NAVER_MOBILE_HEADERS,
        timeout=timeout,
    )
    res.raise_for_status()
    data = res.json()
    if not isinstance(data, list) or not data:
        return pd.DataFrame(columns=OHLCV_COLS)
    rows = []
    for item in data:
        rows.append({
            "date": item.get("localTradedAt"),
            "open": parse_price(item.get("openPrice")),
            "high": parse_price(item.get("highPrice")),
            "low": parse_price(item.get("lowPrice")),
            "close": parse_price(item.get("closePrice")),
            "volume": parse_price(item.get("accumulatedTradingVolume")),
        })
    df = pd.DataFrame(rows).dropna(subset=["close"])
    if df.empty:
        return pd.DataFrame(columns=OHLCV_COLS)
    return normalize_ohlcv(df)


def fetch_daily_ohlcv(ticker: str, days: int = 150) -> pd.DataFrame:
    """일별 OHLCV 조회. 네이버 → FinanceDataReader → yfinance 순으로 시도(실패 시 빈 DF)."""
    ticker = str(ticker).strip()
    if not ticker:
        return pd.DataFrame(columns=OHLCV_COLS)

    # 1) 네이버 증권 (별도 패키지 불필요, 당일 종가까지 반영)
    try:
        df = fetch_naver_daily_ohlcv(ticker)
        if not df.empty:
            return df
    except Exception:
        pass

    # 2) FinanceDataReader
    try:
        import FinanceDataReader as fdr

        start = (_dt.date.today() - _dt.timedelta(days=days)).strftime("%Y-%m-%d")
        df = normalize_ohlcv(fdr.DataReader(ticker, start))
        if not df.empty:
            return df
    except Exception:
        pass

    # 3) yfinance (KOSPI .KS → KOSDAQ .KQ)
    try:
        import yfinance as yf

        for suffix in (".KS", ".KQ"):
            raw = yf.Ticker(f"{ticker}{suffix}").history(period="6mo", interval="1d")
            df = normalize_ohlcv(raw)
            if not df.empty:
                return df
    except Exception:
        pass

    return pd.DataFrame(columns=OHLCV_COLS)
