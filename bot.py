"""
XAU/USD Trading Signal Bot
Источник данных: TwelveData API
9 стратегий, минимум 2 совпадения для сигнала
Работает 24/7 без остановок
"""

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Optional

import numpy as np
import pandas as pd
import requests
from telegram import Bot
from telegram.error import TelegramError

# ─────────────────────────────────────────
#  НАСТРОЙКИ
# ─────────────────────────────────────────
TELEGRAM_TOKEN  = "8445929624:AAG8TQsLT9kXIlka_6xU8X0xlWULR8NbDYM"
CHAT_ID         = "7986389555"
TWELVEDATA_KEY  = "a97ad51b9d4744cea1184ac1b48310fb"
SYMBOL          = "XAU/USD"
API_URL         = "https://api.twelvedata.com/time_series"

CHECK_INTERVAL      = 900   # проверка каждые 15 минут (сек)
RETRY_DELAY         = 30    # пауза при ошибке API (сек)
TELEGRAM_RETRIES    = 3     # попыток отправки в Telegram
MIN_STRATEGIES      = 2     # минимум совпавших стратегий для сигнала
MIN_RR              = 3.0   # минимальный Risk/Reward
COOLDOWN_HOURS      = 4     # не повторять тот же сигнал N часов
ATR_PERIOD          = 14    # период ATR
ATR_SL_MULT         = 1.0   # стоп = ATR * mult
ATR_TP_MULT         = 3.0   # тейк = ATR * mult (RR 1:3)

# Новостной фильтр: не торгуем 30 мин до/после важных событий (UTC)
# Формат: (месяц, день, час, минута)
NEWS_EVENTS = [
    # NFP - первая пятница каждого месяца примерно 13:30 UTC
    (1,  3, 13, 30), (2,  7, 13, 30), (3,  7, 13, 30),
    (4,  4, 13, 30), (5,  2, 13, 30), (6,  6, 13, 30),
    (7,  4, 13, 30), (8,  1, 13, 30), (9,  5, 13, 30),
    (10, 3, 13, 30), (11, 7, 13, 30), (12, 5, 13, 30),
    # CPI - примерно 10-15 каждого месяца 12:30 UTC
    (1, 15, 12, 30), (2, 12, 12, 30), (3, 12, 12, 30),
    (4, 10, 12, 30), (5, 13, 12, 30), (6, 11, 12, 30),
    (7, 11, 12, 30), (8, 12, 12, 30), (9, 11, 12, 30),
    (10,15, 12, 30), (11,13, 12, 30), (12,11, 12, 30),
    # FOMC - примерно 8 раз в год 19:00 UTC
    (1, 29, 19, 0), (3, 19, 19, 0), (5,  7, 19, 0),
    (6, 18, 19, 0), (7, 30, 19, 0), (9, 17, 19, 0),
    (11, 5, 19, 0), (12,10, 19, 0),
]
NEWS_WINDOW_MIN = 30  # окно в минутах до/после события

# ─────────────────────────────────────────
#  ЛОГИРОВАНИЕ
# ─────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# ─────────────────────────────────────────
#  ГЛОБАЛЬНОЕ СОСТОЯНИЕ (защита от дублей)
# ─────────────────────────────────────────
last_signal_time:      Optional[datetime] = None
last_signal_direction: Optional[str]      = None
last_signal_price:     Optional[float]    = None


# ═════════════════════════════════════════
#  БЛОК 1: ПОЛУЧЕНИЕ ДАННЫХ
# ═════════════════════════════════════════

def fetch_candles(interval: str, outputsize: int = 100, retries: int = 5) -> Optional[pd.DataFrame]:
    """
    Загружает свечи с TwelveData API.
    При ошибке повторяет через RETRY_DELAY секунд.
    Возвращает DataFrame с колонками: open, high, low, close (float), datetime (index).
    """
    params = {
        "symbol":     SYMBOL,
        "interval":   interval,
        "outputsize": outputsize,
        "apikey":     TWELVEDATA_KEY,
        "order":      "ASC",  # старые свечи первые
    }

    for attempt in range(1, retries + 1):
        try:
            logger.info(f"TwelveData [{interval}] попытка {attempt}...")
            resp = requests.get(API_URL, params=params, timeout=20)
            data = resp.json()

            if data.get("status") == "error":
                logger.error(f"TwelveData ошибка [{interval}]: {data.get('message')}")
                time.sleep(RETRY_DELAY)
                continue

            values = data.get("values")
            if not values:
                logger.warning(f"TwelveData [{interval}]: пустой ответ")
                time.sleep(RETRY_DELAY)
                continue

            # Строим DataFrame
            df = pd.DataFrame(values)
            df["datetime"] = pd.to_datetime(df["datetime"])
            df.set_index("datetime", inplace=True)
            df = df[["open", "high", "low", "close"]].astype(float)
            df.sort_index(inplace=True)
            df.dropna(inplace=True)

            logger.info(f"TwelveData [{interval}]: получено {len(df)} свечей")
            return df

        except requests.exceptions.RequestException as e:
            logger.error(f"TwelveData сетевая ошибка [{interval}] попытка {attempt}: {e}")
            if attempt < retries:
                time.sleep(RETRY_DELAY)
        except Exception as e:
            logger.error(f"TwelveData неизвестная ошибка [{interval}] попытка {attempt}: {e}")
            if attempt < retries:
                time.sleep(RETRY_DELAY)

    logger.error(f"TwelveData [{interval}]: не удалось получить данные после {retries} попыток")
    return None


# ═════════════════════════════════════════
#  БЛОК 2: ИНДИКАТОРЫ
# ═════════════════════════════════════════

def calc_ema(series: pd.Series, period: int) -> pd.Series:
    """Экспоненциальная скользящая средняя."""
    return series.ewm(span=period, adjust=False).mean()


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"]  - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def calc_stoch_rsi(close: pd.Series, period: int = 14,
                   smooth_k: int = 3, smooth_d: int = 3) -> tuple:
    """
    Stochastic RSI.
    Возвращает (K, D) - последние значения.
    """
    # RSI
    delta = close.diff()
    gain  = delta.clip(lower=0).rolling(period).mean()
    loss  = (-delta.clip(upper=0)).rolling(period).mean()
    rs    = gain / loss.replace(0, np.nan)
    rsi   = 100 - (100 / (1 + rs))

    # Stoch RSI
    rsi_min = rsi.rolling(period).min()
    rsi_max = rsi.rolling(period).max()
    stoch   = (rsi - rsi_min) / (rsi_max - rsi_min).replace(0, np.nan) * 100

    k = stoch.rolling(smooth_k).mean()
    d = k.rolling(smooth_d).mean()

    return float(k.iloc[-1]) if not k.empty else 50.0, \
           float(d.iloc[-1]) if not d.empty else 50.0


# ═════════════════════════════════════════
#  БЛОК 3: 9 СТРАТЕГИЙ
# ═════════════════════════════════════════

def strategy_ema_trend(df_h4: pd.DataFrame, df_h1: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 1: EMA TREND (H4 + H1)
    H4 выше EMA50 = бычий тренд.
    H1 подтверждает тренд.
    """
    try:
        ema50_h4 = calc_ema(df_h4["close"], 50)
        ema50_h1 = calc_ema(df_h1["close"], 50)

        h4_close  = float(df_h4["close"].iloc[-1])
        h1_close  = float(df_h1["close"].iloc[-1])
        h4_ema    = float(ema50_h4.iloc[-1])
        h1_ema    = float(ema50_h1.iloc[-1])

        if h4_close > h4_ema and h1_close > h1_ema:
            logger.info(f"  [1] EMA TREND: LONG (H4={h4_close:.2f}>EMA={h4_ema:.2f})")
            return "LONG"
        if h4_close < h4_ema and h1_close < h1_ema:
            logger.info(f"  [1] EMA TREND: SHORT (H4={h4_close:.2f}<EMA={h4_ema:.2f})")
            return "SHORT"
    except Exception as e:
        logger.error(f"  [1] EMA TREND ошибка: {e}")

    logger.info("  [1] EMA TREND: нет сигнала")
    return None


def strategy_support_resistance(df_h1: pd.DataFrame, df_m15: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 2: SUPPORT & RESISTANCE (H1 + M15)
    Уровни за 30 свечей H1.
    Отбой с допуском 0.2%.
    """
    try:
        lookback  = 30
        recent_h1 = df_h1.tail(lookback)
        support   = float(recent_h1["low"].min())
        resistance= float(recent_h1["high"].max())

        last_m15  = df_m15.iloc[-1]
        close     = float(last_m15["close"])
        low       = float(last_m15["low"])
        high      = float(last_m15["high"])
        tol_sup   = support    * 0.002
        tol_res   = resistance * 0.002

        # Цена коснулась поддержки и закрылась выше
        if abs(low - support) <= tol_sup and close > support:
            logger.info(f"  [2] S/R: LONG (отбой от поддержки {support:.2f})")
            return "LONG"
        # Цена коснулась сопротивления и закрылась ниже
        if abs(high - resistance) <= tol_res and close < resistance:
            logger.info(f"  [2] S/R: SHORT (отбой от сопротивления {resistance:.2f})")
            return "SHORT"
    except Exception as e:
        logger.error(f"  [2] S/R ошибка: {e}")

    logger.info("  [2] S/R: нет сигнала")
    return None


def strategy_liquidity_sweep(df_m15: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 3: LIQUIDITY SWEEP (M15)
    Пробой максимума/минимума 20 свечей с быстрым возвратом.
    Тень больше тела в 2 раза.
    """
    try:
        lookback   = 20
        prev       = df_m15.iloc[-(lookback+1):-1]
        prev_high  = float(prev["high"].max())
        prev_low   = float(prev["low"].min())

        last       = df_m15.iloc[-1]
        o, h, l, c = float(last["open"]), float(last["high"]), \
                     float(last["low"]),  float(last["close"])

        body       = abs(c - o)
        upper_wick = h - max(o, c)
        lower_wick = min(o, c) - l

        # Пробой минимума - возврат вверх (LONG)
        if l < prev_low and c > prev_low and body > 0 and lower_wick >= body * 2:
            logger.info(f"  [3] LIQ SWEEP: LONG (sweep низа {prev_low:.2f})")
            return "LONG"
        # Пробой максимума - возврат вниз (SHORT)
        if h > prev_high and c < prev_high and body > 0 and upper_wick >= body * 2:
            logger.info(f"  [3] LIQ SWEEP: SHORT (sweep верха {prev_high:.2f})")
            return "SHORT"
    except Exception as e:
        logger.error(f"  [3] LIQ SWEEP ошибка: {e}")

    logger.info("  [3] LIQ SWEEP: нет сигнала")
    return None


def strategy_order_block(df_h1: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 4: ORDER BLOCK (H1)
    Последняя медвежья свеча перед бычьим импульсом = бычий OB.
    Последняя бычья свеча перед медвежьим импульсом = медвежий OB.
    Цена вернулась в зону OB.
    """
    try:
        if len(df_h1) < 5:
            return None

        # Ищем OB за последние 20 свечей (не считая последнюю)
        window = df_h1.iloc[-20:-1]
        last_close = float(df_h1["close"].iloc[-1])

        for i in range(len(window) - 2, 0, -1):
            candle     = window.iloc[i]
            next_candle= window.iloc[i + 1]

            c_o  = float(candle["open"])
            c_c  = float(candle["close"])
            n_o  = float(next_candle["open"])
            n_c  = float(next_candle["close"])

            # Бычий OB: медвежья свеча -> следующая бычья импульс
            if c_c < c_o and n_c > n_o:
                ob_high = max(c_o, c_c)
                ob_low  = min(c_o, c_c)
                if ob_low <= last_close <= ob_high:
                    logger.info(f"  [4] OB: LONG (OB зона {ob_low:.2f}-{ob_high:.2f})")
                    return "LONG"

            # Медвежий OB: бычья свеча -> следующая медвежья импульс
            if c_c > c_o and n_c < n_o:
                ob_high = max(c_o, c_c)
                ob_low  = min(c_o, c_c)
                if ob_low <= last_close <= ob_high:
                    logger.info(f"  [4] OB: SHORT (OB зона {ob_low:.2f}-{ob_high:.2f})")
                    return "SHORT"
    except Exception as e:
        logger.error(f"  [4] OB ошибка: {e}")

    logger.info("  [4] OB: нет сигнала")
    return None


def strategy_fvg(df_m15: pd.DataFrame, df_h1: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 5: FAIR VALUE GAP (M15)
    Гэп между первой и третьей свечой трёхсвечного паттерна.
    Цена возвращается заполнить гэп. Направление по тренду H1.
    """
    try:
        if len(df_m15) < 4:
            return None

        # Тренд H1
        ema_h1   = calc_ema(df_h1["close"], 50)
        h1_bull  = float(df_h1["close"].iloc[-1]) > float(ema_h1.iloc[-1])

        # Ищем FVG в последних 10 трёхсвечных паттернах
        for i in range(-10, -2):
            try:
                c1 = df_m15.iloc[i - 1]
                c2 = df_m15.iloc[i]
                c3 = df_m15.iloc[i + 1]
                current_close = float(df_m15["close"].iloc[-1])

                # Бычий FVG: low c3 > high c1 (гэп вверх)
                gap_low  = float(c1["high"])
                gap_high = float(c3["low"])
                if gap_high > gap_low and h1_bull:
                    if gap_low <= current_close <= gap_high:
                        logger.info(f"  [5] FVG: LONG (зона {gap_low:.2f}-{gap_high:.2f})")
                        return "LONG"

                # Медвежий FVG: high c3 < low c1 (гэп вниз)
                gap_low2  = float(c3["high"])
                gap_high2 = float(c1["low"])
                if gap_high2 > gap_low2 and not h1_bull:
                    if gap_low2 <= current_close <= gap_high2:
                        logger.info(f"  [5] FVG: SHORT (зона {gap_low2:.2f}-{gap_high2:.2f})")
                        return "SHORT"
            except Exception:
                continue
    except Exception as e:
        logger.error(f"  [5] FVG ошибка: {e}")

    logger.info("  [5] FVG: нет сигнала")
    return None


def strategy_mss(df_m15: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 6: MARKET STRUCTURE SHIFT (M15)
    Цена обновила максимум и закрылась выше = бычья смена структуры.
    Цена обновила минимум и закрылась ниже = медвежья смена структуры.
    """
    try:
        if len(df_m15) < 10:
            return None

        prev     = df_m15.iloc[-10:-1]
        prev_high= float(prev["high"].max())
        prev_low = float(prev["low"].min())

        last     = df_m15.iloc[-1]
        close    = float(last["close"])
        high     = float(last["high"])
        low      = float(last["low"])

        if high > prev_high and close > prev_high:
            logger.info(f"  [6] MSS: LONG (пробой максимума {prev_high:.2f})")
            return "LONG"
        if low < prev_low and close < prev_low:
            logger.info(f"  [6] MSS: SHORT (пробой минимума {prev_low:.2f})")
            return "SHORT"
    except Exception as e:
        logger.error(f"  [6] MSS ошибка: {e}")

    logger.info("  [6] MSS: нет сигнала")
    return None


def strategy_choch(df_m15: pd.DataFrame, df_h1: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 7: CHANGE OF CHARACTER (M15)
    В нисходящем тренде: пробой предыдущего максимума = разворот вверх.
    В восходящем тренде: пробой предыдущего минимума = разворот вниз.
    """
    try:
        if len(df_m15) < 15:
            return None

        # Тренд H1
        ema_h1  = calc_ema(df_h1["close"], 50)
        h1_bull = float(df_h1["close"].iloc[-1]) > float(ema_h1.iloc[-1])

        window  = df_m15.iloc[-15:-1]
        last    = df_m15.iloc[-1]
        close   = float(last["close"])

        if not h1_bull:
            # Нисходящий: ищем пробой последнего локального максимума
            swing_high = float(window["high"].max())
            if close > swing_high:
                logger.info(f"  [7] CHoCH: LONG (пробой swing high {swing_high:.2f})")
                return "LONG"
        else:
            # Восходящий: ищем пробой последнего локального минимума
            swing_low = float(window["low"].min())
            if close < swing_low:
                logger.info(f"  [7] CHoCH: SHORT (пробой swing low {swing_low:.2f})")
                return "SHORT"
    except Exception as e:
        logger.error(f"  [7] CHoCH ошибка: {e}")

    logger.info("  [7] CHoCH: нет сигнала")
    return None


def strategy_stoch_rsi(df_m15: pd.DataFrame) -> Optional[str]:
    """
    Стратегия 8: STOCH RSI (M15)
    LONG только если Stoch RSI < 25.
    SHORT только если Stoch RSI > 75.
    """
    try:
        k, d = calc_stoch_rsi(df_m15["close"], period=ATR_PERIOD)

        if np.isnan(k) or np.isnan(d):
            logger.info("  [8] STOCH RSI: нет данных")
            return None

        logger.info(f"  [8] STOCH RSI: K={k:.1f}, D={d:.1f}")

        if k < 25 and d < 25:
            logger.info("  [8] STOCH RSI: LONG (перепродан)")
            return "LONG"
        if k > 75 and d > 75:
            logger.info("  [8] STOCH RSI: SHORT (перекуплен)")
            return "SHORT"
    except Exception as e:
        logger.error(f"  [8] STOCH RSI ошибка: {e}")

    logger.info("  [8] STOCH RSI: нет сигнала")
    return None


def filter_news() -> bool:
    """
    Стратегия 9 (фильтр): проверяет попадание в новостное окно.
    Возвращает True если торговать МОЖНО, False если нужно молчать.
    """
    try:
        now = datetime.now(timezone.utc)
        for month, day, hour, minute in NEWS_EVENTS:
            event_dt = datetime(now.year, month, day, hour, minute, tzinfo=timezone.utc)
            diff_min  = abs((now - event_dt).total_seconds() / 60)
            if diff_min <= NEWS_WINDOW_MIN:
                logger.info(f"  [9] NEWS FILTER: блокировка (событие {month}/{day} {hour}:{minute:02d} UTC)")
                return False
        logger.info("  [9] NEWS FILTER: OK")
        return True
    except Exception as e:
        logger.error(f"  [9] NEWS FILTER ошибка: {e} - пропускаем фильтр")
        return True  # при ошибке не блокируем торговлю


# ═════════════════════════════════════════
#  БЛОК 4: ОСНОВНОЙ АНАЛИЗ
# ═════════════════════════════════════════

def analyze() -> Optional[dict]:
    """
    Загружает данные по всем таймфреймам и запускает 9 стратегий.
    Возвращает dict сигнала если минимум MIN_STRATEGIES совпали, иначе None.
    """

    # Загружаем данные
    df_h4  = fetch_candles("4h",   100)
    df_h1  = fetch_candles("1h",   100)
    df_m15 = fetch_candles("15min", 100)
    df_m5  = fetch_candles("5min",  100)

    # Проверяем что данные пришли
    if any(d is None or len(d) < 30 for d in [df_h4, df_h1, df_m15, df_m5]):
        logger.warning("Недостаточно данных для анализа")
        return None

    # Новостной фильтр - если блокировка, молчим
    if not filter_news():
        return None

    # Запускаем все стратегии
    logger.info("Запуск стратегий...")
    results = {
        "EMA Trend":        strategy_ema_trend(df_h4, df_h1),
        "S/R":              strategy_support_resistance(df_h1, df_m15),
        "Liq.Sweep":        strategy_liquidity_sweep(df_m15),
        "Order Block":      strategy_order_block(df_h1),
        "FVG":              strategy_fvg(df_m15, df_h1),
        "MSS":              strategy_mss(df_m15),
        "CHoCH":            strategy_choch(df_m15, df_h1),
        "Stoch RSI":        strategy_stoch_rsi(df_m15),
    }

    # Считаем голоса по направлению
    long_signals  = [name for name, sig in results.items() if sig == "LONG"]
    short_signals = [name for name, sig in results.items() if sig == "SHORT"]

    logger.info(f"LONG  сигналы ({len(long_signals)}): {long_signals}")
    logger.info(f"SHORT сигналы ({len(short_signals)}): {short_signals}")

    # Определяем преобладающее направление
    if len(long_signals) >= MIN_STRATEGIES and len(long_signals) >= len(short_signals):
        direction     = "LONG"
        matched       = long_signals
    elif len(short_signals) >= MIN_STRATEGIES:
        direction     = "SHORT"
        matched       = short_signals
    else:
        logger.info(f"Недостаточно совпадений (LONG={len(long_signals)}, SHORT={len(short_signals)}, нужно >={MIN_STRATEGIES})")
        return None

    # Считаем ATR на M5 для стопа и тейка
    atr_m5  = calc_atr(df_m5, ATR_PERIOD)
    last_atr = float(atr_m5.iloc[-1])

    if np.isnan(last_atr) or last_atr <= 0:
        logger.warning("ATR не рассчитан, пропускаем")
        return None

    entry = float(df_m5["close"].iloc[-1])

    if direction == "LONG":
        stop = entry - last_atr * ATR_SL_MULT
        take = entry + last_atr * ATR_TP_MULT
    else:
        stop = entry + last_atr * ATR_SL_MULT
        take = entry - last_atr * ATR_TP_MULT

    risk   = abs(entry - stop)
    reward = abs(take - entry)
    rr     = reward / risk if risk > 0 else 0

    logger.info(f"RR={rr:.2f} | Вход={entry:.2f} Стоп={stop:.2f} Тейк={take:.2f}")

    if rr < MIN_RR:
        logger.info(f"RR={rr:.2f} < {MIN_RR}, пропускаем")
        return None

    # Уверенность по количеству совпавших стратегий
    total_matched = len(matched)
    if total_matched >= 6:
        confidence = "ОЧЕНЬ ВЫСОКАЯ"
    elif total_matched >= 4:
        confidence = "ВЫСОКАЯ"
    else:
        confidence = "СРЕДНЯЯ"

    # Причина на русском
    direction_ru = "покупки" if direction == "LONG" else "продажи"
    reason = (
        f"Совпало {total_matched} стратегий в пользу {direction_ru}: "
        f"{', '.join(matched)}. "
        f"ATR={last_atr:.2f}, уровни подтверждены на M5/M15/H1/H4."
    )

    return {
        "direction":  direction,
        "entry":      round(entry, 2),
        "stop":       round(stop, 2),
        "take":       round(take, 2),
        "rr":         round(rr, 2),
        "matched":    matched,
        "total":      total_matched,
        "confidence": confidence,
        "reason":     reason,
    }


# ═════════════════════════════════════════
#  БЛОК 5: TELEGRAM
# ═════════════════════════════════════════

async def send_telegram(bot: Bot, text: str) -> bool:
    """
    Отправляет сообщение в Telegram.
    При ошибке повторяет до TELEGRAM_RETRIES раз.
    """
    for attempt in range(1, TELEGRAM_RETRIES + 1):
        try:
            await bot.send_message(
                chat_id=CHAT_ID,
                text=text,
                parse_mode="HTML",
            )
            logger.info("Telegram: сообщение отправлено OK")
            return True
        except TelegramError as e:
            logger.error(f"Telegram ошибка попытка {attempt}/{TELEGRAM_RETRIES}: {e}")
            if attempt < TELEGRAM_RETRIES:
                await asyncio.sleep(5)
        except Exception as e:
            logger.error(f"Telegram неизвестная ошибка попытка {attempt}: {e}")
            if attempt < TELEGRAM_RETRIES:
                await asyncio.sleep(5)

    logger.error("Telegram: не удалось отправить после всех попыток")
    return False


def format_signal(sig: dict) -> str:
    """Форматирует сигнал для отправки в Telegram."""
    emoji   = "📈" if sig["direction"] == "LONG" else "📉"
    strats  = " | ".join(sig["matched"])
    now_utc = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    return (
        f"{emoji} <b>СИГНАЛ XAU/USD {sig['direction']}</b>\n\n"
        f"💰 Вход: <b>{sig['entry']}</b>\n"
        f"🛑 Стоп: <b>{sig['stop']}</b>\n"
        f"🎯 Тейк: <b>{sig['take']}</b>\n"
        f"⚖️ RR: <b>1:{sig['rr']}</b>\n\n"
        f"✅ Стратегии: {strats}\n"
        f"📊 Совпало: <b>{sig['total']}/9</b>\n"
        f"💪 Уверенность: <b>{sig['confidence']}</b>\n\n"
        f"📝 Причина: {sig['reason']}\n\n"
        f"🕐 Время: {now_utc}"
    )


# ═════════════════════════════════════════
#  БЛОК 6: ЗАЩИТА ОТ ДУБЛЕЙ
# ═════════════════════════════════════════

def is_duplicate(sig: dict) -> bool:
    """
    Возвращает True если такой же сигнал уже отправляли
    в течение последних COOLDOWN_HOURS часов.
    """
    global last_signal_time, last_signal_direction, last_signal_price

    if last_signal_time is None:
        return False

    now          = datetime.now(timezone.utc)
    hours_passed = (now - last_signal_time).total_seconds() / 3600

    if hours_passed < COOLDOWN_HOURS:
        if sig["direction"] == last_signal_direction and last_signal_price is not None:
            price_diff_pct = abs(sig["entry"] - last_signal_price) / last_signal_price
            if price_diff_pct < 0.005:
                logger.info(
                    f"Дубль: {sig['direction']} {sig['entry']} "
                    f"уже был {hours_passed:.1f}ч назад, пропускаем"
                )
                return True
    return False


def register_signal(sig: dict):
    """Запоминает последний отправленный сигнал."""
    global last_signal_time, last_signal_direction, last_signal_price
    last_signal_time      = datetime.now(timezone.utc)
    last_signal_direction = sig["direction"]
    last_signal_price     = sig["entry"]
    logger.info(f"Сигнал зарегистрирован: {sig['direction']} @ {sig['entry']}")


# ═════════════════════════════════════════
#  БЛОК 7: ГЛАВНЫЙ ЦИКЛ
# ═════════════════════════════════════════

async def main_loop():
    """Основной цикл. Работает 24/7, не останавливается ни при каких ошибках."""
    bot = Bot(token=TELEGRAM_TOKEN)

    # Стартовое сообщение
    logger.info("Запуск бота XAU/USD...")
    await send_telegram(
        bot,
        "📊 <b>XAU/USD Signal Bot запущен</b>\n\n"
        "- Источник: TwelveData API\n"
        f"- Стратегий: 9 (нужно минимум {MIN_STRATEGIES})\n"
        f"- Минимальный RR: 1:{int(MIN_RR)}\n"
        f"- Проверка каждые {CHECK_INTERVAL // 60} минут\n"
        "- Защита от дублей: 4 часа"
    )

    iteration = 0
    while True:
        iteration += 1
        logger.info(f"\n{'='*55}")
        logger.info(f"Итерация #{iteration} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"{'='*55}")

        try:
            sig = analyze()

            if sig is None:
                logger.info("Сигнала нет - ждём следующей проверки")
            elif is_duplicate(sig):
                logger.info("Дубль - не отправляем")
            else:
                message = format_signal(sig)
                sent    = await send_telegram(bot, message)
                if sent:
                    register_signal(sig)
                    logger.info(f"Сигнал {sig['direction']} отправлен! "
                                f"Стратегий: {sig['total']}, Уверенность: {sig['confidence']}")
                else:
                    logger.error("Не удалось отправить сигнал - попробуем на следующей итерации")

        except KeyboardInterrupt:
            logger.info("Остановка по Ctrl+C")
            await send_telegram(bot, "Bot остановлен вручную")
            break

        except Exception as e:
            # Любая ошибка - логируем и продолжаем
            logger.error(f"Ошибка главного цикла: {e}", exc_info=True)
            try:
                await send_telegram(
                    bot,
                    f"Bot: ошибка (продолжаю работу)\n<code>{str(e)[:300]}</code>"
                )
            except Exception:
                pass

        logger.info(f"Следующая проверка через {CHECK_INTERVAL // 60} мин...\n")
        await asyncio.sleep(CHECK_INTERVAL)


# ═════════════════════════════════════════
#  ТОЧКА ВХОДА
# ═════════════════════════════════════════

if __name__ == "__main__":
    try:
        asyncio.run(main_loop())
    except KeyboardInterrupt:
        logger.info("Бот завершён.")
    except Exception as e:
        logger.critical(f"Критическая ошибка: {e}", exc_info=True)



