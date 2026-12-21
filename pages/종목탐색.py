import streamlit as st
import pandas as pd
import requests
from bs4 import BeautifulSoup
from datetime import datetime, timezone, timedelta
import re
import html
import concurrent.futures

from utils.swing_indicators import (
    MARKET_LABELS,
    OVERHEAT_UNKNOWN_LABEL,
    compute_swing_metrics,
    fetch_daily_ohlcv,
    filter_by_market,
    filter_by_max_price,
    find_double_supply,
    is_true,
    parse_price,
    risk_badge_labels,
    risk_badge_text,
)

# Header for crawler requests
HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
}

# ─────────────────────────────────────────────────────────────
# 네이버 금융 개편(2026) 대응: 구형 sise HTML 크롤링 → 신형 API로 전면 교체
#  - 종목 랭킹(인기검색/거래량/급등/외국인·기관 순매수): stock.naver.com 공식 API
#  - 애널리스트 리포트: m.stock.naver.com 리서치 API
# ─────────────────────────────────────────────────────────────
STOCK_RANK_API = "https://stock.naver.com/api/domestic/market/stock/default"
RESEARCH_API = "https://m.stock.naver.com/api/research/company"
STOCK_API_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36',
    'Referer': 'https://stock.naver.com/',
}
MOBILE_API_HEADERS = {
    'User-Agent': 'Mozilla/5.0 (iPhone; CPU iPhone OS 16_0 like Mac OS X) AppleWebKit/605.1.15 (KHTML, like Gecko) Mobile/15E148',
    'Referer': 'https://m.stock.naver.com/',
}


def _fmt_num(v) -> str:
    """'1234567' / '-9,000'같은 값을 천단위 콤마 문자열로 변환"""
    try:
        return f"{int(float(str(v).replace(',', ''))):,}"
    except Exception:
        return str(v) if v is not None else ""


def _change_str(item: dict) -> str:
    """신형 API 종목 아이템 → '▲ 1,000 (+2.35%)'형식 문자열"""
    try:
        chg = float(str(item.get('prevChangePrice', '0')).replace(',', ''))
        rate = float(str(item.get('prevChangeRate', '0')).replace(',', ''))
    except Exception:
        return ""
    if chg > 0:
        direction = "▲"
    elif chg < 0:
        direction = "▼"
    else:
        direction = ""
    return f"{direction} {abs(int(chg)):,} ({rate:+.2f}%)".strip()


def _change_dir(item: dict) -> str:
    try:
        chg = float(str(item.get('prevChangePrice', '0')).replace(',', ''))
    except Exception:
        return ""
    if chg > 0:
        return "▲"
    if chg < 0:
        return "▼"
    return ""


def _fetch_stock_rank(order_type: str, market_type: str = None, count: int = 30, **extra_params) -> list:
    """stock.naver.com 랭킹 API 호출 (orderType: searchTop/quantTop/up/foreignPureBuy/organizationPureBuy 등)
    - extra_params: alertType(01/02/03) 등 API 필터 파라미터"""
    params = {'orderType': order_type, 'startIdx': 0, 'pageSize': count}
    if market_type:
        params['marketType'] = market_type
    params.update(extra_params)
    res = requests.get(STOCK_RANK_API, params=params, headers=STOCK_API_HEADERS, timeout=10)
    res.raise_for_status()
    data = res.json()
    return data if isinstance(data, list) else []


def _item_meta(item: dict) -> dict:
    """랭킹 API 아이템 → 화면에 숨기는 메타 컬럼(시장·현재가·위험 상태).
    - marketAlertType: 00 없음 / 01 투자주의 / 02 투자경고 / 03 투자위험
    - tradeStopYn == 'Y' 또는 tradableStatus == 'halt' → 거래정지
    - tradableStatus in ('stop', 'sessionRestricted') → 거래불가(일시중단)"""
    tradable_status = str(item.get('tradableStatus') or '')
    return {
        '_시장': MARKET_LABELS.get(str(item.get('sosok')), '기타'),
        '_현재가': parse_price(item.get('nowPrice')),
        '_경보코드': str(item.get('marketAlertType') or '00'),
        '_거래정지': (str(item.get('tradeStopYn') or 'N') == 'Y') or (tradable_status == 'halt'),
        '_거래불가': tradable_status in ('stop', 'sessionRestricted'),
    }


def _rank_to_df(items: list, with_volume: bool = False) -> pd.DataFrame:
    stocks = []
    for i, item in enumerate(items, 1):
        row = {
            '순위': str(i),
            '종목명': item.get('itemname', ''),
            '티커': item.get('itemcode', ''),
            '현재가': _fmt_num(item.get('nowPrice')),
            '등락률': _change_str(item),
        }
        if with_volume:
            row['거래량'] = _fmt_num(item.get('tradeVolume'))
        row.update(_item_meta(item))
        stocks.append(row)
    return pd.DataFrame(stocks)


@st.cache_data(ttl=60)  # 60초 캐싱으로 실시간성을 극대화하되 단기간 반복 로딩 부담 제어
def crawl_naver_popular_stocks() -> pd.DataFrame:
    """
    네이버 증권 실시간 인기 검색 종목 (상위 30) - 신형 API(searchTop)
    - 반환: DataFrame [순위, 종목명, 티커, 현재가, 등락률]
    """
    try:
        items = _fetch_stock_rank('searchTop', count=30)
        if not items:
            return pd.DataFrame()
        return _rank_to_df(items)
    except Exception as e:
        st.warning(f"인기 검색 종목 크롤링 중 오류가 발생했습니다: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=60)
def crawl_naver_volume_top(sosok: int) -> pd.DataFrame:
    """
    네이버 증권 실시간 거래량 상위 종목 - 신형 API(quantTop)
    - sosok: 0 = KOSPI, 1 = KOSDAQ
    """
    market = 'KOSPI' if sosok == 0 else 'KOSDAQ'
    try:
        items = _fetch_stock_rank('quantTop', market_type=market, count=30)
        if not items:
            return pd.DataFrame()
        return _rank_to_df(items, with_volume=True)
    except Exception as e:
        st.warning(f"거래량 상위 크롤링 중 오류가 발생했습니다: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=60)
def crawl_naver_price_surge(sosok: int) -> pd.DataFrame:
    """
    네이버 증권 실시간 주가 급등(상승률 상위) 종목 - 신형 API(up)
    - sosok: 0 = KOSPI, 1 = KOSDAQ
    """
    market = 'KOSPI' if sosok == 0 else 'KOSDAQ'
    try:
        items = _fetch_stock_rank('up', market_type=market, count=30)
        if not items:
            return pd.DataFrame()
        return _rank_to_df(items, with_volume=True)
    except Exception as e:
        st.warning(f"주가 급등 크롤링 중 오류가 발생했습니다: {e}")
        return pd.DataFrame()


def _investor_top_df(order_type: str, count: int = 100) -> pd.DataFrame:
    """외국인/기관 순매수 상위 목록.
    - 이 API는 marketType 파라미터를 무시하므로 통합 목록(최대 100종목)을 받아 온 뒤
      화면에서 '_시장'(sosok) 기준으로 KOSPI/KOSDAQ을 골라낸다."""
    items = _fetch_stock_rank(order_type, count=count)
    stocks = []
    for i, item in enumerate(items, 1):
        row = {
            '순위': str(i),
            '종목명': item.get('itemname', ''),
            '티커': item.get('itemcode', ''),
            '현재가': _fmt_num(item.get('nowPrice')),
            '등락': _change_dir(item),
            '등락률': _change_str(item),
        }
        row.update(_item_meta(item))
        stocks.append(row)
    return pd.DataFrame(stocks)


@st.cache_data(ttl=60)
def crawl_naver_foreigner_top() -> pd.DataFrame:
    """
    네이버 증권 외국인 순매수 상위 종목 - 신형 API(foreignPureBuy, 통합 100종목)
    - 반환: DataFrame [순위, 종목명, 티커, 현재가, 등락, _시장, _현재가, _경보코드, _거래정지, _거래불가]
    """
    try:
        return _investor_top_df('foreignPureBuy')
    except Exception as e:
        st.warning(f"외국인 순매수 상위 크롤링 중 오류가 발생했습니다: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=60)
def crawl_naver_institution_top() -> pd.DataFrame:
    """
    네이버 증권 기관 순매수 상위 종목 - 신형 API(organizationPureBuy, 통합 100종목)
    - 반환: DataFrame [순위, 종목명, 티커, 현재가, 등락, _시장, _현재가, _경보코드, _거래정지, _거래불가]
    """
    try:
        return _investor_top_df('organizationPureBuy')
    except Exception as e:
        st.warning(f"기관 순매수 상위 크롤링 중 오류가 발생했습니다: {e}")
        return pd.DataFrame()


@st.cache_data(ttl=300)  # 상태 목록은 하루 중 자주 바뀌지 않아 5분 캐싱
def crawl_naver_status_sets():
    """
    위험 배지용 종목코드 집합을 네이버 증권 공개 목록에서 한 번에 수집한다.
    - caution(투자주의)/warning(투자경고)/danger(투자위험): orderType=marketAlertType + alertType 01/02/03
    - management(관리종목): orderType=statusTag
    - halt(거래정지): orderType=tradeStopYn
    - 단기과열종목은 공개 API에 종목별 필드가 없어 여기서 다루지 않는다(화면에서 '미확인' 표시).
    - 하나라도 실패하면 None을 반환 → 화면에서 모든 배지를 '미확인'으로 정직하게 표시한다.
    """
    try:
        caution = _fetch_stock_rank('marketAlertType', count=300, alertType='01')
        warning = _fetch_stock_rank('marketAlertType', count=300, alertType='02')
        danger = _fetch_stock_rank('marketAlertType', count=300, alertType='03')
        management = _fetch_stock_rank('statusTag', count=300)
        halt = _fetch_stock_rank('tradeStopYn', count=300)
        return {
            'caution': {str(x.get('itemcode')) for x in caution if x.get('itemcode')},
            'warning': {str(x.get('itemcode')) for x in warning if x.get('itemcode')},
            'danger': {str(x.get('itemcode')) for x in danger if x.get('itemcode')},
            'management': {str(x.get('itemcode')) for x in management if x.get('itemcode')},
            'halt': {str(x.get('itemcode')) for x in halt if x.get('itemcode')},
        }
    except Exception as e:
        st.warning(f"위험 배지(시장경보·관리종목·거래정지) 목록 조회에 실패했습니다: {e}")
        return None


@st.cache_data(ttl=300, show_spinner=False)
def load_swing_metrics(ticker: str) -> dict:
    """종목 1개의 스윙 지표(20일선 이격도·거래량 배수·ATR(14)) 계산 결과(5분 캐싱)."""
    try:
        df = fetch_daily_ohlcv(ticker)
        return compute_swing_metrics(df)
    except Exception as e:
        result = compute_swing_metrics(pd.DataFrame())
        result['reason'] = f'조회 오류: {e}'
        return result


@st.cache_data(ttl=300)  # 리포트는 업데이트 주기가 길어 5분 캐싱
def crawl_naver_analyst_reports() -> pd.DataFrame:
    """
    네이버 증권 리서치 종목분석 리포트 (언급 빈도 순 정렬) - 신형 리서치 API
    - 반환: DataFrame [순위, 종목명, 티커, 언급 빈도, 최근 리포트 제목, 핵심 키워드, 발행 증권사, 최근 발행일, 리포트 링크]
    """
    reports = []
    # 2개 페이지(40개 리포트) 수집하여 빈도 집계의 정확성 향상
    for page in [1, 2]:
        try:
            res = requests.get(RESEARCH_API, params={'page': page}, headers=MOBILE_API_HEADERS, timeout=10)
            res.raise_for_status()
            for item in res.json():
                reports.append({
                    'stock_name': item.get('itemName', ''),
                    'ticker': item.get('itemCode', ''),
                    'title': item.get('title', ''),
                    'report_url': item.get('endUrl', ''),
                    'pdf_url': '',
                    'brokerage': item.get('brokerName', ''),
                    'date': item.get('writeDate', ''),
                    'research_id': item.get('researchId'),
                })
        except Exception as e:
            st.warning(f"애널리스트 리포트 크롤링(페이지 {page}) 중 오류가 발생했습니다: {e}")

    if not reports:
        return pd.DataFrame()

    # 종목별 그룹화 및 빈도 집계
    from collections import defaultdict
    stock_groups = defaultdict(list)
    for rep in reports:
        stock_groups[rep['stock_name']].append(rep)

    freq_list = []
    for stock_name, reps in stock_groups.items():
        # reps[0]은 수집 순서상 가장 최신 리포트
        latest_rep = reps[0]
        freq_list.append({
            'stock_name': stock_name,
            'ticker': latest_rep['ticker'],
            'count': len(reps),
            'latest_title': latest_rep['title'],
            'latest_report_url': latest_rep['report_url'],
            'latest_pdf_url': latest_rep['pdf_url'],
            'latest_brokerage': latest_rep['brokerage'],
            'latest_date': latest_rep['date'],
            'research_id': latest_rep.get('research_id'),
        })

    # 빈도(count) 내림차순, 동일 빈도 시 최신 발행일(latest_date) 내림차순 정렬
    freq_list.sort(key=lambda x: (x['count'], x['latest_date']), reverse=True)
    top_items = freq_list[:10]

    # 상위 10개 종목의 리포트 상세를 병렬 조회하여 투자의견/목표가/요약 추출
    def _fetch_report_detail(item: dict) -> dict:
        """Thread worker: 리서치 상세 API에서 투자의견, 목표가, 핵심 요약 추출"""
        result = {'opinion': '', 'target_price': '', 'summary': ''}
        rid = item.get('research_id')
        if not rid:
            return result
        try:
            r = requests.get(f"{RESEARCH_API}/{rid}", headers=MOBILE_API_HEADERS, timeout=8)
            r.raise_for_status()
            rc = r.json().get('researchContent', {})
            if rc.get('opinion'):
                result['opinion'] = str(rc['opinion']).strip()
            if rc.get('goalPrice'):
                result['target_price'] = f"목표가 {_fmt_num(rc['goalPrice'])}"
            content = rc.get('content', '')
            if content:
                text_only = re.sub(r'<[^>]+>', ' ', content)
                text_only = html.unescape(text_only)
                text_only = re.sub(r'\s+', ' ', text_only).strip()
                if len(text_only) > 20:
                    result['summary'] = text_only[:160]
        except Exception:
            pass
        return result

    with concurrent.futures.ThreadPoolExecutor(max_workers=5) as executor:
        detail_futures = {executor.submit(_fetch_report_detail, item): i for i, item in enumerate(top_items)}
        detail_results = [None] * len(top_items)
        for future in concurrent.futures.as_completed(detail_futures):
            idx = detail_futures[future]
            try:
                detail_results[idx] = future.result()
            except Exception:
                detail_results[idx] = {'opinion': '', 'target_price': '', 'summary': ''}

    # 상위 10개 종목 구성
    sorted_reports = []
    rank_counter = 1
    for i, item in enumerate(top_items):
        detail = detail_results[i] or {'opinion': '', 'target_price': '', 'summary': ''}
        opinion_str = detail.get('opinion', '')
        tp_str = detail.get('target_price', '')
        summary_str = detail.get('summary', '')
        keyword_parts = []
        if opinion_str:
            keyword_parts.append(f"투자의견: {opinion_str}")
        if tp_str:
            keyword_parts.append(tp_str)
        if summary_str:
            keyword_parts.append(summary_str)
        keywords = " | ".join(keyword_parts) if keyword_parts else "-"

        link_url = item['latest_report_url'] or item['latest_pdf_url'] or ""
        sorted_reports.append({
            '순위': str(rank_counter),
            '종목명': f"{item['stock_name']} ({item['ticker']})" if item['ticker'] else item['stock_name'],
            '티커': item['ticker'],
            '언급 빈도': f"{item['count']}회",
            '최근 리포트 제목': item['latest_title'],
            '핵심 키워드': keywords,
            '발행 증권사': item['latest_brokerage'],
            '최근 발행일': item['latest_date'],
            '리포트 링크': link_url
        })
        rank_counter += 1

    return pd.DataFrame(sorted_reports)

def _prepare_table(df: pd.DataFrame, market: str, max_price, double_codes=None) -> pd.DataFrame:
    """시장·최대 주가 필터 적용 후 순위를 1..N으로 재번호한다."""
    if df is None or df.empty:
        return pd.DataFrame()
    out = filter_by_market(df, market)
    out = filter_by_max_price(out, max_price)
    out = out.reset_index(drop=True)
    if not out.empty and '순위' in out.columns:
        out['순위'] = [str(i) for i in range(1, len(out) + 1)]
    if double_codes is not None and not out.empty and '티커' in out.columns:
        out['동시수급'] = out['티커'].astype(str).map(lambda t: 'O' if t in double_codes else '')
    return out


def _add_risk_badge_column(df: pd.DataFrame, status_sets) -> pd.DataFrame:
    """숨김 메타 컬럼(_경보코드·_거래정지·_거래불가)으로 '위험배지' 표시 컬럼을 만든다.
    - status_sets가 None(목록 조회 실패)이면 모든 종목을 '미확인'으로 표시한다."""
    if df is None or df.empty:
        return df
    if not any(c in df.columns for c in ('_경보코드', '_거래정지', '_거래불가')):
        return df
    out = df.copy()
    if status_sets is None:
        out['위험배지'] = '미확인'
        return out
    badges = []
    for _, row in out.iterrows():
        badges.append(risk_badge_text(
            row.get('티커', ''), status_sets,
            item_alert_code=str(row.get('_경보코드') or '00'),
            item_halt=is_true(row.get('_거래정지')),
            item_untradable=is_true(row.get('_거래불가')),
        ))
    out['위험배지'] = badges
    return out


def render_naver_sise_table(df: pd.DataFrame, status_sets=None):
    """
    KOSPI / KOSDAQ 공통 데이터 프레임 렌더링 테이블
    - status_sets: 위험 배지용 종목코드 집합(없으면 '미확인' 표시)
    """
    if df is None or df.empty:
        st.info("표시할 종목이 없습니다. (실시간 데이터 로딩 실패 또는 선택한 필터 조건에 맞는 종목 없음)")
        return

    from utils.ui_style import strip_df_emojis
    df = _add_risk_badge_column(df, status_sets)
    df = strip_df_emojis(df)

    df_display = df.head(10).copy()
    
    # 순위 텍스트 정리
    def make_rank_label(rank):
        r = str(rank).strip()
        return r
        
    df_display["순위"] = df_display["순위"].apply(make_rank_label)
    df_display = df_display.reset_index(drop=True)
    
    # 1, 2, 3위 행 강조 스타일링
    def row_style(row):
        rank_val = row["순위"]
        if str(rank_val).strip() == "1":
            return ["background-color: rgba(255, 215, 0, 0.15); font-weight: bold;"] * len(row)
        elif str(rank_val).strip() == "2":
            return ["background-color: rgba(192, 192, 192, 0.15); font-weight: bold;"] * len(row)
        elif str(rank_val).strip() == "3":
            return ["background-color: rgba(205, 127, 50, 0.15); font-weight: bold;"] * len(row)
        return [""] * len(row)

    def badge_style(row):
        txt = str(row.get("위험배지", ""))
        if any(k in txt for k in ("투자위험", "투자경고", "관리종목", "거래정지", "거래불가")):
            return ["background-color: rgba(220, 53, 69, 0.18); color: #b02a37; font-weight: bold;"]
        if "투자주의" in txt:
            return ["background-color: rgba(253, 126, 20, 0.18); color: #b25d00; font-weight: bold;"]
        if txt == "미확인":
            return ["background-color: rgba(108, 117, 125, 0.15); color: #6c757d;"]
        return [""]
    
    styled_df = df_display.style.apply(row_style, axis=1)
    if "위험배지" in df_display.columns:
        styled_df = styled_df.apply(badge_style, axis=1, subset=["위험배지"])
    
    # 컬럼 설정 구성
    cols_config = {
        "순위": st.column_config.TextColumn("순위", width="small"),
        "종목명": st.column_config.TextColumn("종목명", width="medium"),
        "티커": None,  # 가로 공간 확보를 위해 감춤
        "동시수급": st.column_config.TextColumn("더블수급", width="small", help="외국인·기관 동시 순매수 종목"),
        "위험배지": st.column_config.TextColumn("위험배지", width="medium", help="시장경보(투자주의·경고·위험)·관리종목·거래정지"),
    }
    for hidden_col in df_display.columns:
        if str(hidden_col).startswith('_'):
            cols_config[hidden_col] = None
    
    if "검색 비율" in df_display.columns:
        cols_config["검색 비율"] = st.column_config.TextColumn("검색 비율", width="small")
    if "현재가" in df_display.columns:
        cols_config["현재가"] = st.column_config.TextColumn("현재가", width="small")
    if "등락률" in df_display.columns:
        cols_config["등락률"] = st.column_config.TextColumn("등락률", width="medium")
    if "등락" in df_display.columns:
        cols_config["등락"] = st.column_config.TextColumn("등락", width="small")
    if "거래량" in df_display.columns:
        cols_config["거래량"] = st.column_config.TextColumn("거래량", width="small")
    if "리포트 제목" in df_display.columns:
        cols_config["리포트 제목"] = st.column_config.TextColumn("리포트 제목", width="large")
    if "증권사" in df_display.columns:
        cols_config["증권사"] = st.column_config.TextColumn("증권사", width="medium")
    if "작성일" in df_display.columns:
        cols_config["작성일"] = st.column_config.TextColumn("작성일", width="small")
    if "최근 리포트 제목" in df_display.columns:
        cols_config["최근 리포트 제목"] = st.column_config.TextColumn("최근 리포트 제목", width="large")
    if "발행 증권사" in df_display.columns:
        cols_config["발행 증권사"] = st.column_config.TextColumn("발행 증권사", width="medium")
    if "최근 발행일" in df_display.columns:
        cols_config["최근 발행일"] = st.column_config.TextColumn("최근 발행일", width="small")
    if "언급 빈도" in df_display.columns:
        cols_config["언급 빈도"] = st.column_config.TextColumn("언급 빈도", width="small")
        
    st.dataframe(
        styled_df,
        use_container_width=True,
        height=388,
        hide_index=True,
        column_config=cols_config
    )


def render_double_supply_table(df: pd.DataFrame, status_sets=None):
    """외국인·기관 동시 순매수(더블 수급) 전용 테이블."""
    if df is None or df.empty:
        st.info("선택한 시장·최대 주가 조건에서 외국인·기관 동시 순매수 종목이 없습니다.")
        return
    df = _add_risk_badge_column(df, status_sets)
    from utils.ui_style import strip_df_emojis
    df = strip_df_emojis(df)
    disp = df.head(15).copy().reset_index(drop=True)
    disp["순위"] = [str(i) for i in range(1, len(disp) + 1)]
    cols_config = {
        "순위": st.column_config.TextColumn("순위", width="small"),
        "종목명": st.column_config.TextColumn("종목명", width="medium"),
        "티커": None,
        "시장": st.column_config.TextColumn("시장", width="small"),
        "현재가": st.column_config.TextColumn("현재가", width="small"),
        "등락률": st.column_config.TextColumn("등락률", width="medium"),
        "외국인순위": st.column_config.TextColumn("외국인 순위", width="small"),
        "기관순위": st.column_config.TextColumn("기관 순위", width="small"),
        "위험배지": st.column_config.TextColumn("위험배지", width="medium"),
    }
    for hidden_col in disp.columns:
        if str(hidden_col).startswith('_'):
            cols_config[hidden_col] = None
    st.dataframe(
        disp,
        use_container_width=True,
        height=min(60 + 36 * len(disp), 420),
        hide_index=True,
        column_config=cols_config,
    )


def render_analyst_reports_table(df: pd.DataFrame):
    """
    애널리스트 리포트 전용 렌더링 테이블
    - '리포트 링크'커럼을 LinkColumn으로 만들어 켜릭 시 최신 리포트를 새 브라우저 탭에서 열도록 구현
    """
    if df.empty:
        st.info("리포트 데이터를 불러올 수 없습니다.")
        return

    from utils.ui_style import strip_df_emojis
    df = strip_df_emojis(df)

    df_display = df.head(10).copy()

    # 순위 텍스트 정리
    def make_rank_label(rank):
        r = str(rank).strip()
        return r
    df_display["순위"] = df_display["순위"].apply(make_rank_label)
    df_display = df_display.reset_index(drop=True)

    # 1~3위 행 강조 스타일
    def row_style(row):
        rank_val = row["순위"]
        if str(rank_val).strip() == "1":
            return ["background-color: rgba(255, 215, 0, 0.15); font-weight: bold;"] * len(row)
        elif str(rank_val).strip() == "2":
            return ["background-color: rgba(192, 192, 192, 0.15); font-weight: bold;"] * len(row)
        elif str(rank_val).strip() == "3":
            return ["background-color: rgba(205, 127, 50, 0.15); font-weight: bold;"] * len(row)
        return [""] * len(row)
    styled_df = df_display.style.apply(row_style, axis=1)

    # 커럼 설정: '리포트 링크'를 LinkColumn으로 설정하여 켜릭 시 네이버 리포트 페이지가 새 탭에서 열림
    cols_config = {
        "순위": st.column_config.TextColumn("순위", width="small"),
        "티커": None,  # 숨김
        "리포트 링크": st.column_config.LinkColumn(
            "리포트 열기",
            display_text="최신 리포트 보기",
            width="medium"
        ),
        "종목명": st.column_config.TextColumn("종목명", width="medium"),
        "언급 빈도": st.column_config.TextColumn("언급 빈도", width="small"),
        "최근 리포트 제목": st.column_config.TextColumn("최근 리포트 제목", width="large"),
        "핵심 키워드": st.column_config.TextColumn("핵심 키워드", width="large"),
        "발행 증권사": st.column_config.TextColumn("발행 증권사", width="medium"),
        "최근 발행일": st.column_config.TextColumn("최근 발행일", width="small"),
    }

    st.dataframe(
        styled_df,
        use_container_width=True,
        height=450,
        hide_index=True,
        column_config=cols_config,
        column_order=["순위", "종목명", "언급 빈도", "최근 리포트 제목", "핵심 키워드", "발행 증권사", "최근 발행일", "리포트 링크"]
    )

def render_youtube_rank_page():
    from utils.ui_style import apply_common_style
    apply_common_style()
    """
    실시간 수급 및 가격 지표 기반 선행 종목 탐색 엔진 (app.py 호환 진입점)
    """
    st.title("실시간 코스피·코스닥(KOSPI/KOSDAQ) 거래량 급증 및 주가 급등 종목 탐색")
    
    st.markdown("""
    이 대시보드는 주식 시장의 실시간 가격, 수급, 거래량 정보를 모니터링합니다.
    작성 속도가 느리고 과거 사실만 기록하는 일반 뉴스보다 훨씬 선행하여 자금의 이동을 알려주는 **'거래량 및 주가 돌파 데이터(Market Trinity)'**를 네이버 금융에서 60초 간격으로 초고속 추적합니다.
    시장 선택(KOSPI/KOSDAQ/전체)과 **최대 주가 필터**, **외국인·기관 동시 순매수(더블 수급)**, **스윙 진입·손절 지표**(20일선 이격도·거래량 배수·ATR), **위험 자동 배지**(시장경보·관리종목·거래정지)를 함께 제공합니다.
    """)
    
    # 아코디언 가이드 최적화
    with st.expander("실시간 거래량 및 가격 선행 지표 탐색기 작동 원리 자세히 보기", expanded=False):
        st.markdown("""
        이 탐색기는 뉴스 미디어의 정보 지연 문제를 완벽히 해결하기 위해 주식 트레이딩의 핵심 요소인 **'개인 관심도(Search)', '외국인 관심도(Foreigner Net Buy)', '유동성(Volume)', '모멘텀(Price)'**을 결합하여 시장의 자금 흐름을 선제적으로 포착합니다.
        
        #### 1. 개인 관심도: 실시간 인기 검색 종목
        * 포털 사이트 내 투자자들의 실시간 개별 종목 검색 볼륨 트렌드를 포착합니다. 개인 투자자들의 투자 심리 쏠림 및 시장의 단기 이슈를 가장 즉각적으로 반영합니다.
        
        #### 2. 외국인 관심도: 외국인 실시간 순매수 상위 종목
        * 당일 외국인 투자자들의 자금이 집중 유입되는 순매수 상위 종목입니다. 외국인 메이저 자금의 매수 트렌드와 장기 관심도를 직접적으로 나타냅니다.
        
        #### 3. 기관 관심도: 기관 실시간 순매수 상위 종목
        * 당일 기관 투자자들의 순매수 상위 종목입니다. **외국인 + 기관이 동시에 순매수하는 '더블 수급'** 종목은 특히 높은 단기 상승력을 보여줍니다.
        
        #### 4. 유동성 (선행 지표): 실시간 거래량 상위 종목
        * 기술적 분석에서 **"거래량은 주가에 선행한다"**는 절대 원칙에 기반합니다.
        * KOSPI 및 KOSDAQ 각 시장의 실시간 총 거래량 상위 종목을 추출하여 기관/외국인 자금(Smart Money)이 유입되는 시장 유동성 병목 지점을 포착합니다.
        
        #### 5. 모멘텀: 실시간 주가 급등 종목
        * 당일 강한 상승 돌파 거래량과 함께 가격 상승 변동폭이 극대화되는 상방 모멘텀 종목을 추출합니다. 당일 주도 테마의 대장주 및 변동성 돌파 거래 타겟을 신속하게 식별할 수 있습니다.
        
        #### 6. 소액·코스닥 필터와 더블 수급
        * 시장(KOSPI / KOSDAQ / 전체)과 최대 주가(10,000원 이하, 5,000원 이하, 직접 입력 등)를 바꿔가며 모든 순위표를 필터링합니다.
        * 외국인 순매수 상위 100종목과 기관 순매수 상위 100종목의 교집합을 **'외국인·기관 동시 순매수(더블 수급)'** 표로 따로 모아 보여줍니다.
        
        #### 7. 스윙 진입·손절 지표
        * **20일 이동평균선 이격도(%)** = (최근 종가 ÷ 20일 이동평균 − 1) × 100. 20일선 부근(±3%)은 눌림목·균형, +7% 이상은 단기 과열·추격 주의로 판정합니다.
        * **20일 평균 거래량 대비 배수** = 당일 거래량 ÷ 직전 20거래일 평균 거래량(당일 제외). 1.5배 이상이면 거래량 급증으로 봅니다.
        * **ATR(14) 비율(%)** = Wilder 방식 ATR(14) ÷ 최근 종가 × 100. 장중 평균 변동폭을 나타내며, 2×ATR을 권장 손절폭 참고값으로 표시합니다(투자 권유가 아닌 참고 지표).
        
        #### 8. 위험 자동 배지
        * 네이버 금융 공개 목록 기준으로 **투자주의·투자경고·투자위험**(시장경보), **관리종목**, **거래정지** 여부를 종목마다 자동 표시합니다.
        * **단기과열종목**은 무료 공개 API에서 종목별 조회가 제공되지 않아 정상으로 간주하지 않고 '미확인'으로 표시합니다.
        """)
        
    st.markdown("---")
    
    # 실시간 데이터 갱신 제어 및 마지막 업데이트 시간
    col_refresh, col_time = st.columns([1.5, 5])
    with col_refresh:
        if st.button("실시간 수급 데이터 갱신", use_container_width=True):
            st.cache_data.clear()
            if "market_data" in st.session_state:
                del st.session_state["market_data"]
            st.rerun()
            
    with col_time:
        last_updated = st.session_state.get("market_last_updated", "미조회")
        st.markdown(f"<div style='padding-top: 5px; color: gray;'>마지막 업데이트 시각: <b>{last_updated}</b> (60초 주기로 최신 정보 갱신)</div>", unsafe_allow_html=True)
        
    st.markdown("---")

    # ── 소액·코스닥 필터 (시장 선택 · 최대 주가) ──
    st.markdown("### 소액·코스닥 필터")
    fcol_market, fcol_price, fcol_guide = st.columns([1.0, 1.6, 3.4])
    with fcol_market:
        market_choice = st.selectbox(
            "시장 선택",
            ["KOSPI", "KOSDAQ", "전체"],
            index=0,
            help="아래 1~9번 모든 표(순위표·더블 수급·스윙 지표 목록)에 적용됩니다.",
        )
    with fcol_price:
        price_choice = st.selectbox(
            "최대 주가",
            ["전체", "10,000원 이하", "5,000원 이하", "3,000원 이하", "직접 입력"],
            index=0,
            help="현재가가 선택한 금액 이하인 종목만 표시합니다.",
        )
        if price_choice == "직접 입력":
            max_price = st.number_input("최대 주가(원)", min_value=0, value=10000, step=500)
        else:
            max_price = {
                "전체": None,
                "10,000원 이하": 10000,
                "5,000원 이하": 5000,
                "3,000원 이하": 3000,
            }.get(price_choice)
    with fcol_guide:
        st.caption(
            "시장과 최대 주가를 고르면 아래 1~9번의 모든 표에 적용됩니다. "
            "순위표의 '위험배지' 열은 시장경보(투자주의·경고·위험)·관리종목·거래정지를 표시하고, "
            "단기과열은 공개 API로 확인할 수 없어 '미확인'으로 처리합니다. "
            "외국인·기관 순매수 표의 '더블수급' 열은 두 주체가 동시에 순매수한 종목입니다."
        )

    st.markdown("---")
    
    # 60초 TTL 캐싱 데이터 로딩
    if "market_data" not in st.session_state or "foreigner" not in st.session_state["market_data"] or "reports" not in st.session_state["market_data"] or "institution" not in st.session_state["market_data"] or "status_sets" not in st.session_state["market_data"]:
        with st.spinner("실시간 시장 데이터(인기검색/외인·기관 순매수/리포트/거래상위/급등/위험배지)를 크롤링 중입니다..."):
            # 1. 인기검색
            df_popular = crawl_naver_popular_stocks()
            # 2. 외국인 순매수 상위 (통합 100종목)
            df_foreigner = crawl_naver_foreigner_top()
            # 3. 기관 순매수 상위 (통합 100종목)
            df_institution = crawl_naver_institution_top()
            # 4. 애널리스트 리포트 언급 종목
            df_reports = crawl_naver_analyst_reports()
            # 5. 거래상위 (KOSPI & KOSDAQ)
            df_vol_kospi = crawl_naver_volume_top(0)
            df_vol_kosdaq = crawl_naver_volume_top(1)
            # 6. 주가급등 (KOSPI & KOSDAQ)
            df_surge_kospi = crawl_naver_price_surge(0)
            df_surge_kosdaq = crawl_naver_price_surge(1)
            # 7. 위험 배지용 상태 목록 (시장경보/관리종목/거래정지)
            df_status_sets = crawl_naver_status_sets()
            
            st.session_state["market_data"] = {
                "popular": df_popular,
                "foreigner": df_foreigner,
                "institution": df_institution,
                "reports": df_reports,
                "vol_kospi": df_vol_kospi,
                "vol_kosdaq": df_vol_kosdaq,
                "surge_kospi": df_surge_kospi,
                "surge_kosdaq": df_surge_kosdaq,
                "status_sets": df_status_sets,
            }
            st.session_state["market_last_updated"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            
    # Load from session state
    m_data = st.session_state["market_data"]
    df_popular = m_data["popular"]
    df_foreigner = m_data.get("foreigner", pd.DataFrame())
    df_institution = m_data.get("institution", pd.DataFrame())
    df_reports = m_data.get("reports", pd.DataFrame())
    df_vol_kospi = m_data["vol_kospi"]
    df_vol_kosdaq = m_data["vol_kosdaq"]
    df_surge_kospi = m_data["surge_kospi"]
    df_surge_kosdaq = m_data["surge_kosdaq"]
    status_sets = m_data.get("status_sets")

    # 더블 수급(외국인·기관 동시 순매수) 교집합 — 선택한 시장 기준
    df_double_all = find_double_supply(df_foreigner, df_institution, market=market_choice)
    double_codes = set(df_double_all['티커'].astype(str)) if not df_double_all.empty else set()


    def _render_market_rank_block(df, double_codes):
        """외국인/기관 순매수 표를 시장 선택에 맞춰 렌더링.
        - 전체: KOSPI/KOSDAQ 탭으로 나눠 표시 (반쪽 열 폭을 고려)
        - KOSPI/KOSDAQ: 선택 시장만 표시"""
        if market_choice == "전체":
            tab_k, tab_q = st.tabs(["KOSPI", "KOSDAQ"])
            with tab_k:
                render_naver_sise_table(_prepare_table(df, "KOSPI", max_price, double_codes), status_sets)
            with tab_q:
                render_naver_sise_table(_prepare_table(df, "KOSDAQ", max_price, double_codes), status_sets)
        else:
            render_naver_sise_table(_prepare_table(df, market_choice, max_price, double_codes), status_sets)

    def _render_dual_block(df_k, df_q, label):
        """거래량 상위·주가 급등처럼 KOSPI/KOSDAQ 두 표를 나란히 보여주되,
        시장 선택이 KOSPI/KOSDAQ이면 해당 시장만 표시."""
        if market_choice == "전체":
            c1, c2 = st.columns(2)
            with c1:
                st.markdown(f"#### KOSPI {label}")
                render_naver_sise_table(_prepare_table(df_k, "KOSPI", max_price), status_sets)
            with c2:
                st.markdown(f"#### KOSDAQ {label}")
                render_naver_sise_table(_prepare_table(df_q, "KOSDAQ", max_price), status_sets)
        else:
            src = df_k if market_choice == "KOSPI" else df_q
            st.markdown(f"#### {market_choice} {label}")
            render_naver_sise_table(_prepare_table(src, market_choice, max_price), status_sets)

    # --- 1행: 실시간 인기 검색 종목 (개인 관심도) & 외국인 순매수 상위 종목 (외국인 관심도) ---
    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("1. 실시간 포털 인기 검색 종목 (개인 관심도)")
        st.caption("네이버 금융에서 현재 개인 투자자들이 가장 집중적으로 검색하고 토론하는 실시간 관심 종목 리스트입니다. 시장 선택은 검색 종목의 시장에도 적용됩니다.")
        render_naver_sise_table(_prepare_table(df_popular, market_choice, max_price), status_sets)
        
    with col_b:
        st.subheader("2. 외국인 실시간 순매수 상위 종목 (외국인 관심도)")
        st.caption(f"당일 외국인 투자자들의 자금이 유입되며 순매수 강세를 보이는 종목입니다. (시장: {market_choice} · 외국인 순매수 상위 100종목에서 시장 필터)")
        _render_market_rank_block(df_foreigner, double_codes)
        
    st.markdown("---")

    # --- 1.5행: 기관 순매수 상위 종목 ---
    st.subheader("3. 기관 실시간 순매수 상위 종목 (기관 관심도)")
    st.caption("당일 기관 투자자들이 순매수하는 상위 종목입니다. 외국인과 함께 시장을 주도하는 스마트머니의 흐름을 파악할 수 있습니다.")
    col_inst, col_inst_fill = st.columns([1, 1])
    with col_inst:
        _render_market_rank_block(df_institution, double_codes)
    with col_inst_fill:
        st.info("**기관 순매수 해석 가이드**\n\n기관과 외국인이 동시에 순매수하는 종목은 **'더블 수급 호재'** 신호로, 단기 상승 모멘텀이 발생할 가능성이 높습니다. 아래 **7. 외국인·기관 동시 순매수(더블 수급)** 섹션에서 두 리스트의 공통 종목을 모아 확인하세요.")
    
    st.markdown("---")


    # --- 2행: 실시간 거래량 상위 종목 (KOSPI vs KOSDAQ) ---
    st.subheader("4. 실시간 거래량 상위 종목 (기관/외인 수급 및 거래 유동성)")
    st.caption("KOSPI 및 KOSDAQ 시장에서 대량 거래가 유입되어 유동성 쏠림이 극대화된 종목 리스트입니다. 거래량은 수급의 선행 시그널입니다.")
    _render_dual_block(df_vol_kospi, df_vol_kosdaq, "거래량 상위")
    st.markdown("---")

    # --- 3행: 실시간 주가 급등 종목 (KOSPI vs KOSDAQ) ---
    st.subheader("5. 실시간 주가 급등 종목 (상방 모멘텀 및 호재 돌파)")
    st.caption("당일 거래량 증가를 수반하며 가격 등락 변동률이 가장 높은 상방 돌파 주도 테마 종목 리스트입니다.")
    _render_dual_block(df_surge_kospi, df_surge_kosdaq, "주가 급등")

    st.markdown("---")

    # --- 4행: 최근 증권사 애널리스트 리포트 언급 종목 ---
    st.subheader("6. 최근 증권사 애널리스트 리포트 언급 종목 (최신 분석 동향)")
    st.caption("국내 주요 증권사 리서치 센터에서 발행한 최신 종목 분석 리포트 현황입니다. 애널리스트의 분석 대상이 된 최신 관심 종목 흐름을 나타냅니다.")
    render_analyst_reports_table(df_reports)

    st.markdown("---")

    # --- 7번: 외국인·기관 동시 순매수(더블 수급) ---
    st.subheader("7. 외국인·기관 동시 순매수 종목 (더블 수급)")
    st.caption("당일 외국인 순매수 상위 100종목과 기관 순매수 상위 100종목의 교집합입니다. 양쪽 모두 상위권인 종목 순으로 정렬하며, 시장·최대 주가 필터가 적용됩니다.")
    df_double_view = filter_by_max_price(df_double_all, max_price).reset_index(drop=True)
    if not df_double_view.empty:
        df_double_view["순위"] = [str(i + 1) for i in range(len(df_double_view))]
    render_double_supply_table(df_double_view, status_sets)

    st.markdown("---")

    # --- 8번: 스윙 진입·손절 지표 ---
    st.subheader("8. 스윙 진입·손절 지표 (20일선 이격도 · 거래량 배수 · ATR(14))")
    st.caption("최근 종가 기준으로 20일 이동평균선 이격도(%), 20일 평균 거래량 대비 당일 거래량 배수, ATR(14) 비율(%)을 계산합니다. 외부 호출은 종목당 1회·최대 10종목으로 제한하고 5분간 캐시합니다.")

    # 관심 종목 후보: 현재 필터가 적용된 순위표에 나오는 종목
    candidate_frames = [df_popular, df_foreigner, df_institution, df_vol_kospi, df_vol_kosdaq, df_surge_kospi, df_surge_kosdaq]
    candidates = {}
    for frm in candidate_frames:
        view = _prepare_table(frm, market_choice, max_price)
        if view.empty or '티커' not in view.columns:
            continue
        # 각 순위표에 실제로 표시되는 상위 10종목을 후보로 사용
        for _, r in view.head(10).iterrows():
            code = str(r.get('티커', '')).strip()
            if code and code not in candidates:
                candidates[code] = str(r.get('종목명', '')).strip()

    # 기본 선택: 선택한 시장의 거래량 상위 상위 5종목
    default_codes = []
    vol_frames = []
    if market_choice in ("KOSPI", "전체"):
        vol_frames.append(df_vol_kospi)
    if market_choice in ("KOSDAQ", "전체"):
        vol_frames.append(df_vol_kosdaq)
    for frm in vol_frames:
        view = _prepare_table(frm, market_choice, max_price)
        for code in view.get('티커', pd.Series(dtype=str)).astype(str).tolist():
            if code in candidates and code not in default_codes:
                default_codes.append(code)
            if len(default_codes) >= 5:
                break
        if len(default_codes) >= 5:
            break
    if not default_codes:
        default_codes = list(candidates.keys())[:5]

    label_to_code = {f"{candidates[c]} ({c})": c for c in candidates}
    options_labels = list(label_to_code.keys())
    default_labels = [f"{candidates[c]} ({c})" for c in default_codes]

    swing_col1, swing_col2 = st.columns([1.6, 1])
    with swing_col1:
        selected_labels = st.multiselect(
            "스윙 지표를 계산할 종목 (최대 10개)",
            options=options_labels,
            default=default_labels,
            max_selections=10,
            help="선택한 시장·최대 주가 필터가 적용된 순위표(각 상위 10종목)에 나온 종목 중에서 고릅니다. 그 외 종목은 아래 티커 직접 입력을 이용하세요.",
        )
    with swing_col2:
        manual_tickers_input = st.text_input(
            "티커 직접 입력 (쉼표 구분, 예: 049480, 122350)",
            value="",
            help="순위표에 없는 종목도 6자리 티커(숫자만 입력하면 0을 채움)로 계산할 수 있습니다.",
        )

    swing_tickers = []
    for lbl in selected_labels:
        code = label_to_code.get(lbl)
        if code and code not in swing_tickers:
            swing_tickers.append(code)
    for tok in re.split(r"[,\s]+", (manual_tickers_input or "").strip()):
        tok = tok.strip().upper()
        if not tok:
            continue
        if tok.isdigit() and len(tok) < 6:
            tok = tok.zfill(6)
        if tok not in swing_tickers:
            swing_tickers.append(tok)
    if len(swing_tickers) > 10:
        st.caption(f"최대 10종목까지만 계산합니다. 앞 10종목만 사용: {', '.join(swing_tickers[:10])}")
        swing_tickers = swing_tickers[:10]

    if not swing_tickers:
        st.info("종목을 선택하거나 티커를 입력하면 스윙 지표를 계산합니다.")
    else:
        with st.spinner(f"스윙 지표 계산 중... ({len(swing_tickers)}종목, 최초 1회 외부 조회 후 5분 캐시)"):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=min(5, len(swing_tickers))) as executor:
                    swing_results = list(executor.map(load_swing_metrics, swing_tickers))
            except Exception:
                swing_results = [load_swing_metrics(t) for t in swing_tickers]

        swing_rows = []
        failed_notes = []
        for code, metrics in zip(swing_tickers, swing_results):
            name = candidates.get(code, '')
            if not metrics.get('available'):
                failed_notes.append(f"{code} ({metrics.get('reason', '조회 실패')})")
                swing_rows.append({
                    '종목명': name or code, '티커': code, '기준일': '-', '현재가': '-',
                    '20일선': '-', '이격도(%)': '확인불가', '거래량배수(20일)': '확인불가',
                    'ATR(14)': '-', 'ATR(%)': '확인불가', '권장손절가(2×ATR)': '-', '손절폭(%)': '-',
                    '이격도 판정': metrics.get('reason', '확인불가'), '거래량 판정': '확인불가', '변동성(ATR%) 판정': '확인불가',
                })
                continue
            dev = metrics.get('ma20_dev_pct')
            vr = metrics.get('vol_ratio')
            atr = metrics.get('atr14')
            atr_pct = metrics.get('atr_pct')
            stop = metrics.get('stop_2atr_price')
            stop_pct = metrics.get('stop_2atr_pct')
            swing_rows.append({
                '종목명': name or code,
                '티커': code,
                '기준일': metrics.get('date', ''),
                '현재가': f"{metrics['price']:,.0f}",
                '20일선': f"{metrics['ma20']:,.0f}",
                '이격도(%)': f"{dev:+.1f}%" if dev is not None else '확인불가',
                '거래량배수(20일)': f"{vr:.2f}배" if vr is not None else '확인불가',
                'ATR(14)': f"{atr:,.0f}" if atr is not None else '확인불가',
                'ATR(%)': f"{atr_pct:.1f}%" if atr_pct is not None else '확인불가',
                '권장손절가(2×ATR)': f"{stop:,.0f}" if stop is not None else '확인불가',
                '손절폭(%)': f"{stop_pct:.1f}%" if stop_pct is not None else '확인불가',
                '이격도 판정': metrics.get('ma_signal', '확인불가'),
                '거래량 판정': metrics.get('vol_signal', '확인불가'),
                '변동성(ATR%) 판정': metrics.get('atr_signal', '확인불가'),
            })
        swing_df = pd.DataFrame(swing_rows)
        st.dataframe(swing_df, use_container_width=True, hide_index=True, height=min(60 + 36 * len(swing_df), 430))
        if failed_notes:
            st.caption("조회 실패/데이터 부족: " + " / ".join(failed_notes))
        st.caption("※ 이격도 = (최근 종가 ÷ 20일 단순이동평균 − 1)×100. 거래량 배수 = 당일 거래량 ÷ 직전 20거래일 평균 거래량(당일 제외). ATR(14) = Wilder 방식, ATR(%) = ATR ÷ 최근 종가 × 100. 권장 손절가·손절폭은 2×ATR 참고값이며 투자 권유가 아닙니다.")

    st.markdown("---")

    # --- 9번: 위험 자동 배지 ---
    st.subheader("9. 위험 자동 배지 (시장경보 · 관리종목 · 거래정지)")
    st.caption("네이버 금융 공개 목록에서 확인 가능한 범위만 표시합니다: 투자주의·투자경고·투자위험(시장경보), 관리종목, 거래정지. 단기과열종목은 공개 API로 종목별 조회가 제공되지 않아 정상으로 꾸미지 않고 '미확인'으로 표시합니다.")
    if status_sets is None:
        st.warning("위험 배지 목록을 불러오지 못해 이번 조회에서는 모든 종목의 위험 배지가 '미확인'입니다. (데이터 갱신 버튼을 눌러 다시 시도해 보세요.)")
    else:
        badge_map = {}
        for frm in candidate_frames:
            view = _prepare_table(frm, market_choice, max_price)
            if view.empty or '티커' not in view.columns:
                continue
            for _, r in view.iterrows():
                code = str(r.get('티커', '')).strip()
                if not code or code in badge_map:
                    continue
                labels = risk_badge_labels(
                    code, status_sets,
                    item_alert_code=str(r.get('_경보코드') or '00'),
                    item_halt=is_true(r.get('_거래정지')),
                    item_untradable=is_true(r.get('_거래불가')),
                )
                if labels:
                    badge_map[code] = {
                        '종목명': r.get('종목명', ''),
                        '티커': code,
                        '시장': r.get('_시장', ''),
                        '현재가': r.get('현재가', ''),
                        '위험 배지': '·'.join(labels),
                        '단기과열': OVERHEAT_UNKNOWN_LABEL,
                    }
        if not badge_map:
            st.success("현재 조건의 순위 목록에서 시장경보·관리종목·거래정지 배지에 해당하는 종목이 없습니다. (단기과열 여부: 미확인)")
        else:
            badge_df = pd.DataFrame(list(badge_map.values()))
            st.markdown(f"**현재 불러온 순위 목록(시장={market_choice}, 최대 주가={price_choice})에서 위험 배지가 확인된 종목: {len(badge_df)}개**")
            st.dataframe(badge_df, use_container_width=True, hide_index=True, height=min(60 + 36 * len(badge_df), 420))
            st.caption("※ '위험 배지'는 시장경보(투자주의·경고·위험)·관리종목·거래정지 기준입니다. '단기과열'은 공개 API 미제공으로 전 종목 '미확인'이며, '이상 없음'으로 처리하지 않습니다.")

if __name__ == "__main__":
    render_youtube_rank_page()
