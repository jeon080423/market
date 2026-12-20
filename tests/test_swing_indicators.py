"""utils/swing_indicators.py 단위 테스트 (표준 unittest, 네트워크 불필요).

실행: python3 -m unittest discover -s tests -v
"""
import unittest

import numpy as np
import pandas as pd

from utils.swing_indicators import (
    build_status_sets,
    classify_atr_pct,
    classify_ma_deviation,
    classify_volume_ratio,
    compute_atr,
    compute_ma_deviation,
    compute_swing_metrics,
    compute_true_range,
    compute_volume_ratio,
    filter_by_market,
    filter_by_max_price,
    find_double_supply,
    normalize_ohlcv,
    parse_price,
    risk_badge_labels,
    risk_badge_text,
)


def _dummy_ohlcv(days=40, base=1000.0, step=0.0, vol=100_000, last_vol=None, last_close=None):
    """단순 합성 OHLCV (날짜 오름차순)."""
    rows = []
    dates = pd.date_range("2026-01-01", periods=days, freq="B")
    for i, d in enumerate(dates):
        close = base + step * i
        rows.append({
            "date": d,
            "open": close - 10,
            "high": close + 50,
            "low": close - 50,
            "close": close,
            "volume": vol,
        })
    if last_close is not None:
        rows[-1]["close"] = last_close
    if last_vol is not None:
        rows[-1]["volume"] = last_vol
    return pd.DataFrame(rows)


class TestParsing(unittest.TestCase):
    def test_parse_price(self):
        self.assertEqual(parse_price("2,885"), 2885.0)
        self.assertEqual(parse_price(2885), 2885.0)
        self.assertEqual(parse_price("28,250"), 28250.0)
        self.assertIsNone(parse_price("-"))
        self.assertIsNone(parse_price(None))
        self.assertIsNone(parse_price("abc"))
        self.assertIsNone(parse_price(float("nan")))


class TestMovingAverageDeviation(unittest.TestCase):
    def test_flat_series_zero_deviation(self):
        close = pd.Series([1000.0] * 30)
        self.assertAlmostEqual(compute_ma_deviation(close, 20), 0.0, places=9)

    def test_known_deviation(self):
        close = pd.Series([1000.0] * 19 + [1100.0])
        ma = (19 * 1000.0 + 1100.0) / 20
        expected = (1100.0 / ma - 1.0) * 100.0
        self.assertAlmostEqual(compute_ma_deviation(close, 20), expected, places=9)
        # 약 +9.45%
        self.assertAlmostEqual(compute_ma_deviation(close, 20), 9.452736318407958, places=6)

    def test_insufficient_data(self):
        self.assertIsNone(compute_ma_deviation(pd.Series([1000.0] * 19), 20))

    def test_only_last_20_values_used(self):
        old = [1.0] * 10  # 오래된 값이 평균에 섞이면 안 됨
        recent = [1000.0] * 19 + [1050.0]
        dev = compute_ma_deviation(pd.Series(old + recent), 20)
        expected_ma = (19 * 1000.0 + 1050.0) / 20
        self.assertAlmostEqual(dev, (1050.0 / expected_ma - 1.0) * 100.0, places=9)


class TestVolumeRatio(unittest.TestCase):
    def test_known_ratio(self):
        vol = pd.Series([1000] * 20 + [2500])
        self.assertAlmostEqual(compute_volume_ratio(vol, 20), 2.5, places=9)

    def test_today_excluded_from_average(self):
        # 당일이 평균에 포함되면 최대 1~20배 범위로 왜곡되지 않는다는 의미 확인
        vol = pd.Series([1000] * 20 + [4000])
        self.assertAlmostEqual(compute_volume_ratio(vol, 20), 4.0, places=9)

    def test_insufficient_data_and_zero_base(self):
        self.assertIsNone(compute_volume_ratio(pd.Series([1000] * 20), 20))
        self.assertIsNone(compute_volume_ratio(pd.Series([0] * 20 + [1000]), 20))


class TestATR(unittest.TestCase):
    def test_constant_range(self):
        days = 30
        high = pd.Series([1050.0] * days)
        low = pd.Series([950.0] * days)
        close = pd.Series([1000.0] * days)
        tr = compute_true_range(high, low, close)
        self.assertTrue((tr == 100.0).all())
        self.assertAlmostEqual(compute_atr(high, low, close, 14), 100.0, places=9)

    def test_wilder_smoothing_with_gap(self):
        days = 30
        high = [1050.0] * days
        low = [950.0] * days
        close = [1000.0] * days
        # 마지막 날: 전일종가 1000, 고가 1200, 저가 1100 → TR = max(100, 200, 100) = 200
        high[-1] = 1200.0
        low[-1] = 1100.0
        close[-1] = 1150.0
        atr = compute_atr(pd.Series(high), pd.Series(low), pd.Series(close), 14)
        # 초기 ATR=100 → 마지막 TR(200) 반영: (100*13 + 200)/14
        self.assertAlmostEqual(atr, (100.0 * 13 + 200.0) / 14.0, places=9)

    def test_insufficient_data(self):
        high = pd.Series([1050.0] * 13)
        low = pd.Series([950.0] * 13)
        close = pd.Series([1000.0] * 13)
        self.assertIsNone(compute_atr(high, low, close, 14))


class TestSwingMetrics(unittest.TestCase):
    def test_metrics_on_synthetic_ohlcv(self):
        df = _dummy_ohlcv(days=40, base=1000.0, step=10.0, vol=100_000, last_vol=300_000)
        m = compute_swing_metrics(df)
        self.assertTrue(m["available"])
        last_close = 1000.0 + 10.0 * 39  # 1390
        self.assertAlmostEqual(m["price"], last_close, places=6)
        ma20 = np.mean([1000.0 + 10.0 * i for i in range(20, 40)])
        self.assertAlmostEqual(m["ma20"], ma20, places=6)
        self.assertAlmostEqual(m["ma20_dev_pct"], (last_close / ma20 - 1.0) * 100.0, places=6)
        self.assertAlmostEqual(m["vol_ratio"], 3.0, places=6)
        # 고가-저가 = 100, 전일 종가 대비 갭 없음(고가 +50, 저가 -50) → TR=100
        self.assertAlmostEqual(m["atr14"], 100.0, places=6)
        self.assertAlmostEqual(m["atr_pct"], 100.0 / last_close * 100.0, places=6)
        self.assertAlmostEqual(m["stop_2atr_price"], last_close - 200.0, places=6)
        self.assertAlmostEqual(m["stop_2atr_pct"], m["atr_pct"] * 2.0, places=6)
        self.assertEqual(m["ma_signal"], classify_ma_deviation(m["ma20_dev_pct"]))
        self.assertEqual(m["vol_signal"], "폭증(3배↑)")
        # 날짜는 YYYY-MM-DD 문자열
        self.assertRegex(m["date"], r"^\d{4}-\d{2}-\d{2}$")

    def test_blank_or_short_data(self):
        self.assertFalse(compute_swing_metrics(pd.DataFrame())["available"])
        self.assertFalse(compute_swing_metrics(_dummy_ohlcv(days=10))["available"])
        self.assertIn("부족", compute_swing_metrics(_dummy_ohlcv(days=10))["reason"])

    def test_naver_style_columns_are_normalized(self):
        # 네이버 모바일 API 응답을 흉내 낸 컬럼(금액 콤마 포함, 최신일이 첫 행)
        rows = []
        for i in range(25):
            day = (pd.Timestamp("2026-11-01") + pd.Timedelta(days=i)).strftime("%Y-%m-%d")
            rows.append({
                "localTradedAt": day,
                "openPrice": "1,000",
                "highPrice": "1,050",
                "lowPrice": "950",
                "closePrice": f"{1000 + i * 10:,}",
                "accumulatedTradingVolume": 1000 * (i + 1),
            })
        raw = pd.DataFrame(list(reversed(rows)))  # 최신 행이 먼저
        norm = normalize_ohlcv(raw)
        self.assertEqual(list(norm.columns), ["date", "open", "high", "low", "close", "volume"])
        self.assertTrue(norm["date"].is_monotonic_increasing)
        m = compute_swing_metrics(raw)
        self.assertTrue(m["available"])
        self.assertAlmostEqual(m["price"], 1240.0, places=6)
        self.assertEqual(m["date"], "2026-11-25")


class TestClassifiers(unittest.TestCase):
    def test_ma_deviation_labels(self):
        self.assertEqual(classify_ma_deviation(None), "확인불가")
        self.assertIn("과열", classify_ma_deviation(15.0))
        self.assertIn("과열", classify_ma_deviation(7.0))
        self.assertIn("상회", classify_ma_deviation(3.0))
        self.assertIn("눌림목", classify_ma_deviation(0.0))
        self.assertIn("눌림목", classify_ma_deviation(-2.9))
        self.assertIn("하회", classify_ma_deviation(-3.0))

    def test_volume_and_atr_labels(self):
        self.assertEqual(classify_volume_ratio(None), "확인불가")
        self.assertEqual(classify_volume_ratio(3.0), "폭증(3배↑)")
        self.assertEqual(classify_volume_ratio(1.5), "급증(1.5배↑)")
        self.assertEqual(classify_volume_ratio(1.0), "평균 수준")
        self.assertEqual(classify_volume_ratio(0.5), "거래 위축")
        self.assertEqual(classify_atr_pct(None), "확인불가")
        self.assertEqual(classify_atr_pct(8.0), "변동성 매우 큼")
        self.assertEqual(classify_atr_pct(4.0), "변동성 큼")
        self.assertEqual(classify_atr_pct(2.0), "보통")
        self.assertEqual(classify_atr_pct(1.0), "낮음")


class TestFilters(unittest.TestCase):
    def _df(self):
        return pd.DataFrame([
            {"순위": "1", "종목명": "가", "티커": "000001", "현재가": "2,885", "_현재가": 2885, "_시장": "KOSDAQ"},
            {"순위": "2", "종목명": "나", "티커": "000002", "현재가": "12,400", "_현재가": 12400, "_시장": "KOSPI"},
            {"순위": "3", "종목명": "다", "티커": "000003", "현재가": "4,900", "_현재가": 4900, "_시장": "KOSDAQ"},
            {"순위": "4", "종목명": "라", "티커": "000004", "현재가": "", "_현재가": None, "_시장": "KOSDAQ"},
        ])

    def test_market_filter(self):
        df = self._df()
        self.assertEqual(len(filter_by_market(df, "전체")), 4)
        self.assertEqual(filter_by_market(df, "KOSDAQ")["티커"].tolist(), ["000001", "000003", "000004"])
        self.assertEqual(filter_by_market(df, "KOSPI")["티커"].tolist(), ["000002"])
        self.assertEqual(len(filter_by_market(df, None)), 4)

    def test_max_price_filter(self):
        df = self._df()
        self.assertEqual(len(filter_by_max_price(df, None)), 4)
        self.assertEqual(filter_by_max_price(df, 5000)["티커"].tolist(), ["000001", "000003"])
        self.assertEqual(filter_by_max_price(df, 10000)["티커"].tolist(), ["000001", "000003"])
        self.assertEqual(filter_by_max_price(df, 30000)["티커"].tolist(), ["000001", "000002", "000003"])
        # 현재가 문자열만 있는 DF도 필터 가능
        only_display = df[["순위", "종목명", "티커", "현재가"]]
        self.assertEqual(filter_by_max_price(only_display, 3000)["티커"].tolist(), ["000001"])


class TestDoubleSupply(unittest.TestCase):
    def _frames(self):
        foreign = pd.DataFrame([
            {"순위": "1", "종목명": "에이", "티커": "111111", "현재가": "1,000", "등락": "▲", "_시장": "KOSDAQ", "_현재가": 1000, "_경보코드": "00", "_거래정지": False, "_거래불가": False},
            {"순위": "2", "종목명": "비", "티커": "222222", "현재가": "2,000", "등락": "▼", "_시장": "KOSPI", "_현재가": 2000, "_경보코드": "01", "_거래정지": False, "_거래불가": False},
            {"순위": "3", "종목명": "씨", "티커": "333333", "현재가": "3,000", "등락": "▲", "_시장": "KOSDAQ", "_현재가": 3000, "_경보코드": "00", "_거래정지": False, "_거래불가": False},
        ])
        inst = pd.DataFrame([
            {"순위": "4", "종목명": "씨", "티커": "333333", "현재가": "3,000", "등락": "▲", "_시장": "KOSDAQ", "_현재가": 3000, "_경보코드": "00", "_거래정지": False, "_거래불가": False},
            {"순위": "5", "종목명": "에이", "티커": "111111", "현재가": "1,000", "등락": "▲", "_시장": "KOSDAQ", "_현재가": 1000, "_경보코드": "00", "_거래정지": False, "_거래불가": False},
            {"순위": "6", "종목명": "디", "티커": "444444", "현재가": "4,000", "등락": "▼", "_시장": "KOSPI", "_현재가": 4000, "_경보코드": "00", "_거래정지": False, "_거래불가": False},
        ])
        return foreign, inst

    def test_intersection_and_order(self):
        foreign, inst = self._frames()
        out = find_double_supply(foreign, inst, market="전체")
        self.assertEqual(out["티커"].tolist(), ["111111", "333333"])
        # 외국인 1위+기관 5위(합 6) < 외국인 3위+기관 4위(합 7)
        self.assertEqual(out["외국인순위"].tolist(), ["1", "3"])
        self.assertEqual(out["기관순위"].tolist(), ["5", "4"])
        self.assertEqual(out["순위"].tolist(), ["1", "2"])

    def test_market_filter_and_no_overlap(self):
        foreign, inst = self._frames()
        self.assertEqual(find_double_supply(foreign, inst, market="KOSDAQ")["티커"].tolist(), ["111111", "333333"])
        self.assertTrue(find_double_supply(foreign, inst, market="KOSPI").empty)
        self.assertTrue(find_double_supply(pd.DataFrame(), inst).empty)
        self.assertTrue(find_double_supply(foreign[foreign["_시장"] == "KOSPI"], inst[inst["_시장"] == "KOSDAQ"]).empty)


class TestRiskBadges(unittest.TestCase):
    def test_status_and_labels(self):
        sets = build_status_sets(
            caution=["000003"], warning=["000002"], danger=["000001"],
            management=["000002"], halt=["000004"],
        )
        self.assertEqual(risk_badge_labels("000001", sets), ["투자위험"])
        self.assertEqual(risk_badge_labels("000002", sets), ["투자경고", "관리종목"])
        self.assertEqual(risk_badge_labels("000003", sets), ["투자주의"])
        self.assertEqual(risk_badge_labels("000004", sets), ["거래정지"])
        self.assertEqual(risk_badge_labels("000009", sets), [])
        # 아이템 자체 필드로도 잡힌다
        self.assertEqual(risk_badge_labels("000009", sets, item_alert_code="02"), ["투자경고"])
        self.assertEqual(risk_badge_labels("000009", sets, item_halt=True), ["거래정지"])
        self.assertEqual(risk_badge_labels("000009", sets, item_untradable=True), ["거래불가"])

    def test_unknown_when_status_sets_none(self):
        self.assertEqual(risk_badge_text("000001", None), "미확인")
        self.assertEqual(risk_badge_labels("000001", None), [])

    def test_text(self):
        sets = build_status_sets(caution=["000003"])
        self.assertEqual(risk_badge_text("000003", sets), "투자주의")
        self.assertEqual(risk_badge_text("000009", sets), "이상 없음")


if __name__ == "__main__":
    unittest.main()
