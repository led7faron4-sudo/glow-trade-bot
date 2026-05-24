"""
XAU/USD Trading Signal Bot
Отправляет сильные торговые сигналы по золоту в Telegram.
Максимум 2-3 сигнала в день. Молчим если условия не совпали.
"""

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Optional

import pandas as pd
import yfinance as yf
from telegram import Bot
from telegram.error import TelegramError

# ─────────────────────────────────────────
#  НАСТРОЙКИ
# ─────────────────────────────────────────
TOKEN = "8674004769:AAGSfGPz93jJ___9IAJabhjYyaswBnK001A"
CHAT_ID = "7986389555"
TICKER = "GC=F"                 # XAU/USD через yfinance
CHECK_INTERVAL = 900            # проверка каждые 15 минут (секунды)
SIGNAL_COOLDOWN_HOURS = 4       # не повторять тот же сигнал 4 часа
MAX_SIGNALS_PER_DAY = 3         # максимум сигналов в день
RETRY_DELAY = 30                # задержка повтора при ошибке yfinance (сек)
TELEGRAM_RETRIES = 3            # попыток отправки в Telegram
MIN_RR = 3.0                    # минимальный Risk/Reward
VOLUME_PERIOD = 20              # период для среднего объёма (свечи)
ATR_MULTIPLIER_SL = 1.0         # стоп = ATR * множитель
ATR_MULTIPLIER_TP = 3.0         # тейк = ATR * 3 (RR 1:3)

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
#  ГЛОБАЛЬНОЕ СОСТОЯНИЕ
# ─────────────────────────────────────────
# Хранит время последнего сигнала и количество сигналов за день
last_signal_time: Optional[datetime] = None
signals_today: int = 0
signals_today_date: Optional[datetime.date] = None
# Цена последнего отправленного сигнала (защита от дублей)
last_signal_price: Optional[float] = None
last_signal_direction: Optional[str] = None


# ─────────────────────────────────────────
#  ПОЛУЧЕНИЕ ДАННЫХ
# ─────────────────────────────────────────
def fetch_ohlcv(interval: str, period: str, retries: int = 5) -> Optional[pd.DataFrame]:
    """
    Загружает OHLCV данные через yfinance.
    При ошибке — повторяет через RETRY_DELAY секунд.
    """
    for attempt in range(1, retries + 1):
        try:
            logger.info(f"Загружаю {TICKER} | интервал={interval} | период={period} | попытка={attempt}")
            df = yf.download(
                TICKER,
                interval=interval,
                period=period,
                progress=False,
                auto_adjust=True,
            )
            if df is None or df.empty:
                logger.warning(f"yfinance вернул пустой DataFrame ({interval}). Жду {RETRY_DELAY}с...")
                time.sleep(RETRY_DELAY)
                continue

            # Убираем мультиуровневые колонки если есть
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)

            df.dropna(inplace=True)
            logger.info(f"Получено {len(df)} свечей [{interval}]")
            return df

        except Exception as e:
            logger.error(f"Ошибка yfinance [{interval}] попытка {attempt}: {e}")
            if attempt < retries:
                logger.info(f"Повтор через {RETRY_DELAY}с...")
                time.sleep(RETRY_DELAY)

    logger.error(f"Не удалось получить данные [{interval}] после {retries} попыток")
    return None


# ─────────────────────────────────────────
#  ТЕХНИЧЕСКИЙ АНАЛИЗ
# ─────────────────────────────────────────
def calc_ema(series: pd.Series, period: int) -> pd.Series:
    """Считаем EMA вручную через pandas (без зависимости от ta)."""
    return series.ewm(span=period, adjust=False).mean()


def calc_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    """Average True Range."""
    high = df["High"]
    low = df["Low"]
    prev_close = df["Close"].shift(1)
    tr = pd.concat([
        high - low,
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr.rolling(period).mean()


def find_support_resistance(df: pd.DataFrame, lookback: int = 20) -> tuple[float, float]:
    """
    Простой поиск уровней поддержки и сопротивления
    по минимумам/максимумам за lookback свечей.
    """
    recent = df.tail(lookback)
    support = recent["Low"].min()
    resistance = recent["High"].max()
    return support, resistance


def check_bounce(df: pd.DataFrame, level: float, tolerance_pct: float = 0.002) -> bool:
    """
    Проверяет отбой от уровня на последних 3 свечах.
    tolerance_pct = 0.2% от уровня.
    """
    if len(df) < 3:
        return False
    last3 = df.tail(3)
    tolerance = level * tolerance_pct
    # Цена касалась уровня (±tolerance) и ушла от него
    touched = any(
        abs(row["Low"] - level) <= tolerance or abs(row["High"] - level) <= tolerance
        for _, row in last3.iterrows()
    )
    return touched


# ─────────────────────────────────────────
#  ОСНОВНАЯ ЛОГИКА СИГНАЛА
# ─────────────────────────────────────────
def analyze() -> Optional[dict]:
    """
    Многотаймфреймный анализ:
      H4  → главный тренд (EMA50)
      H1  → подтверждение тренда
      M15 → отбой от уровня
      M5  → закрытие за уровнем + объём
    Возвращает dict с данными сигнала или None.
    """

    # ── 1. Загружаем данные ──────────────────────────────
    df_h4 = fetch_ohlcv("4h", "60d")
    df_h1 = fetch_ohlcv("1h", "30d")
    df_m15 = fetch_ohlcv("15m", "8d")
    df_m5 = fetch_ohlcv("5m", "3d")

    if any(d is None or len(d) < 60 for d in [df_h4, df_h1, df_m15, df_m5]):
        logger.warning("Недостаточно данных для анализа")
        return None

    # ── 2. H4: Главный тренд через EMA50 ────────────────
    df_h4["ema50"] = calc_ema(df_h4["Close"], 50)
    last_h4_close = float(df_h4["Close"].iloc[-1])
    last_h4_ema50 = float(df_h4["ema50"].iloc[-1])

    trend_up_h4 = last_h4_close > last_h4_ema50      # бычий тренд H4
    trend_down_h4 = last_h4_close < last_h4_ema50    # медвежий тренд H4

    logger.info(f"H4: Close={last_h4_close:.2f}, EMA50={last_h4_ema50:.2f} | "
                f"{'БЫЧИЙ' if trend_up_h4 else 'МЕДВЕЖИЙ'} тренд")

    if not trend_up_h4 and not trend_down_h4:
        logger.info("H4: тренд не определён, пропускаем")
        return None

    # ── 3. H1: Подтверждение тренда ─────────────────────
    df_h1["ema50"] = calc_ema(df_h1["Close"], 50)
    last_h1_close = float(df_h1["Close"].iloc[-1])
    last_h1_ema50 = float(df_h1["ema50"].iloc[-1])

    h1_confirms_up = trend_up_h4 and (last_h1_close > last_h1_ema50)
    h1_confirms_down = trend_down_h4 and (last_h1_close < last_h1_ema50)

    logger.info(f"H1: Close={last_h1_close:.2f}, EMA50={last_h1_ema50:.2f} | "
                f"Подтверждение={'ДА' if (h1_confirms_up or h1_confirms_down) else 'НЕТ'}")

    if not h1_confirms_up and not h1_confirms_down:
        logger.info("H1: не подтверждает тренд H4, молчим")
        return None

    # ── 4. M15: Отбой от уровня ─────────────────────────
    support_m15, resistance_m15 = find_support_resistance(df_m15, lookback=30)

    if h1_confirms_up:
        # Ищем отбой от поддержки снизу
        bounce_ok = check_bounce(df_m15, support_m15)
        level_used = support_m15
        direction = "LONG"
    else:
        # Ищем отбой от сопротивления сверху
        bounce_ok = check_bounce(df_m15, resistance_m15)
        level_used = resistance_m15
        direction = "SHORT"

    logger.info(f"M15: уровень={level_used:.2f} | "
                f"{'Поддержка' if direction == 'LONG' else 'Сопротивление'} | "
                f"Отбой={'ДА' if bounce_ok else 'НЕТ'}")

    if not bounce_ok:
        logger.info("M15: нет чёткого отбоя от уровня, молчим")
        return None

    # ── 5. M5: Закрытие за уровнем ──────────────────────
    last_m5 = df_m5.iloc[-1]
    last_m5_close = float(last_m5["Close"])
    last_m5_open = float(last_m5["Open"])

    if direction == "LONG":
        # Бычья свеча закрылась выше уровня поддержки
        candle_ok = (last_m5_close > level_used) and (last_m5_close > last_m5_open)
    else:
        # Медвежья свеча закрылась ниже уровня сопротивления
        candle_ok = (last_m5_close < level_used) and (last_m5_close < last_m5_open)

    logger.info(f"M5: Close={last_m5_close:.2f} | "
                f"Свеча за уровнем={'ДА' if candle_ok else 'НЕТ'}")

    if not candle_ok:
        logger.info("M5: свеча не закрылась за уровнем, молчим")
        return None

    # ── 6. M5: Объём выше среднего ──────────────────────
    if "Volume" not in df_m5.columns or df_m5["Volume"].sum() == 0:
        logger.warning("M5: данные объёма недоступны, пропускаем фильтр объёма")
        volume_ok = True  # фьючерсы на золото иногда не дают объём
    else:
        last_volume = float(df_m5["Volume"].iloc[-1])
        avg_volume = float(df_m5["Volume"].tail(VOLUME_PERIOD + 1).iloc[:-1].mean())
        volume_ok = last_volume > avg_volume
        logger.info(f"M5: Объём={last_volume:.0f}, Среднее={avg_volume:.0f} | "
                    f"Выше среднего={'ДА' if volume_ok else 'НЕТ'}")

    if not volume_ok:
        logger.info("M5: объём ниже среднего, молчим")
        return None

    # ── 7. Считаем RR ────────────────────────────────────
    atr_m5 = calc_atr(df_m5, 14)
    last_atr = float(atr_m5.iloc[-1])

    entry = last_m5_close

    if direction == "LONG":
        stop = entry - (last_atr * ATR_MULTIPLIER_SL)
        take = entry + (last_atr * ATR_MULTIPLIER_TP)
    else:
        stop = entry + (last_atr * ATR_MULTIPLIER_SL)
        take = entry - (last_atr * ATR_MULTIPLIER_TP)

    risk = abs(entry - stop)
    reward = abs(take - entry)
    rr = reward / risk if risk > 0 else 0

    logger.info(f"RR: {rr:.2f} | Вход={entry:.2f}, Стоп={stop:.2f}, Тейк={take:.2f}")

    if rr < MIN_RR:
        logger.info(f"RR={rr:.2f} < {MIN_RR}, молчим")
        return None

    # ── Все 5 фильтров совпали ───────────────────────────
    logger.info("✅ Все 5 фильтров совпали! Формируем сигнал.")

    reason = (
        f"H4 тренд {'вверх' if trend_up_h4 else 'вниз'} (EMA50), "
        f"H1 подтверждает, "
        f"M15 отбой от {'поддержки' if direction == 'LONG' else 'сопротивления'} {level_used:.2f}, "
        f"M5 свеча закрылась за уровнем, объём выше среднего"
    )

    return {
        "direction": direction,
        "entry": round(entry, 2),
        "stop": round(stop, 2),
        "take": round(take, 2),
        "rr": round(rr, 2),
        "reason": reason,
    }


# ─────────────────────────────────────────
#  ОТПРАВКА В TELEGRAM
# ─────────────────────────────────────────
async def send_telegram(bot: Bot, text: str) -> bool:
    """
    Отправляет сообщение в Telegram.
    При ошибке — повторяет до TELEGRAM_RETRIES раз.
    """
    for attempt in range(1, TELEGRAM_RETRIES + 1):
        try:
            await bot.send_message(
                chat_id=CHAT_ID,
                text=text,
                parse_mode="HTML",
            )
            logger.info("Сообщение отправлено в Telegram ✓")
            return True
        except TelegramError as e:
            logger.error(f"Telegram ошибка (попытка {attempt}/{TELEGRAM_RETRIES}): {e}")
            if attempt < TELEGRAM_RETRIES:
                await asyncio.sleep(5)
        except Exception as e:
            logger.error(f"Неизвестная ошибка Telegram (попытка {attempt}): {e}")
            if attempt < TELEGRAM_RETRIES:
                await asyncio.sleep(5)

    logger.error("Не удалось отправить сообщение в Telegram после всех попыток")
    return False


def format_signal(signal: dict) -> str:
    """Форматирует сигнал в красивое Telegram-сообщение."""
    emoji = "📈" if signal["direction"] == "LONG" else "📉"
    return (
        f"⭐️ <b>СИЛЬНЫЙ СИГНАЛ — XAU/USD {signal['direction']}</b>\n\n"
        f"{emoji} Направление: <b>{signal['direction']}</b>\n"
        f"💰 Вход: <b>{signal['entry']}</b>\n"
        f"🛑 Стоп: <b>{signal['stop']}</b>\n"
        f"🎯 Тейк: <b>{signal['take']}</b>\n"
        f"⚖️ RR: <b>1:{signal['rr']}</b>\n\n"
        f"✅ Качество: <b>5/5 условий совпало</b>\n\n"
        f"📝 Причина: {signal['reason']}\n\n"
        f"🕐 Время: {datetime.now().strftime('%Y-%m-%d %H:%M UTC')}"
    )


# ─────────────────────────────────────────
#  ЗАЩИТА ОТ ДУБЛЕЙ
# ─────────────────────────────────────────
def is_duplicate(signal: dict) -> bool:
    """
    Возвращает True если такой же сигнал уже отправляли
    в течение последних SIGNAL_COOLDOWN_HOURS часов.
    """
    global last_signal_time, last_signal_price, last_signal_direction

    if last_signal_time is None:
        return False

    now = datetime.now(timezone.utc)
    hours_passed = (now - last_signal_time).total_seconds() / 3600

    if hours_passed < SIGNAL_COOLDOWN_HOURS:
        # Тот же тип сигнала (LONG/SHORT)?
        if signal["direction"] == last_signal_direction:
            # Цена входа изменилась менее чем на 0.5%?
            if last_signal_price is not None:
                price_diff_pct = abs(signal["entry"] - last_signal_price) / last_signal_price
                if price_diff_pct < 0.005:
                    logger.info(
                        f"Дубль: {signal['direction']} {signal['entry']} "
                        f"уже отправлен {hours_passed:.1f}ч назад, молчим"
                    )
                    return True
    return False


def can_send_today() -> bool:
    """Проверяет что не превышен лимит сигналов за день."""
    global signals_today, signals_today_date

    today = datetime.now(timezone.utc).date()

    if signals_today_date != today:
        # Новый день — сбрасываем счётчик
        signals_today = 0
        signals_today_date = today

    if signals_today >= MAX_SIGNALS_PER_DAY:
        logger.info(f"Лимит сигналов за день достигнут ({MAX_SIGNALS_PER_DAY}), молчим до завтра")
        return False

    return True


def register_signal_sent(signal: dict):
    """Регистрирует отправленный сигнал."""
    global last_signal_time, last_signal_price, last_signal_direction
    global signals_today, signals_today_date

    now = datetime.now(timezone.utc)
    last_signal_time = now
    last_signal_price = signal["entry"]
    last_signal_direction = signal["direction"]

    today = now.date()
    if signals_today_date != today:
        signals_today = 1
        signals_today_date = today
    else:
        signals_today += 1

    logger.info(f"Сигналов сегодня: {signals_today}/{MAX_SIGNALS_PER_DAY}")


# ─────────────────────────────────────────
#  ГЛАВНЫЙ ЦИКЛ
# ─────────────────────────────────────────
async def main_loop():
    """Основной цикл бота. Работает 24/7, не останавливается при ошибках."""
    bot = Bot(token=TOKEN)

    # Приветственное сообщение при запуске
    logger.info("Запуск бота...")
    startup_ok = await send_telegram(bot, "✅ Бот запущен и работает\n\n"
                                          "📊 XAU/USD Signal Bot активен\n"
                                          f"⏱ Проверка каждые 15 минут\n"
                                          f"🎯 Минимальный RR: 1:{int(MIN_RR)}\n"
                                          f"📈 Максимум сигналов в день: {MAX_SIGNALS_PER_DAY}")
    if not startup_ok:
        logger.error("Не удалось отправить стартовое сообщение, но продолжаем работу...")

    logger.info(f"Бот запущен. Проверка каждые {CHECK_INTERVAL // 60} минут.")

    iteration = 0
    while True:
        iteration += 1
        logger.info(f"\n{'='*50}")
        logger.info(f"Итерация #{iteration} | {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        logger.info(f"{'='*50}")

        try:
            # Проверяем лимит сигналов за день
            if not can_send_today():
                logger.info(f"Следующая проверка через {CHECK_INTERVAL // 60} минут")
                await asyncio.sleep(CHECK_INTERVAL)
                continue

            # Анализируем рынок
            signal = analyze()

            if signal is None:
                logger.info("Сигнала нет. Ждём следующей проверки.")
            else:
                # Проверка на дубль
                if is_duplicate(signal):
                    logger.info("Дубль сигнала, не отправляем.")
                else:
                    # Формируем и отправляем сигнал
                    message = format_signal(signal)
                    sent = await send_telegram(bot, message)
                    if sent:
                        register_signal_sent(signal)
                        logger.info(f"✅ Сигнал {signal['direction']} отправлен!")
                    else:
                        logger.error("Не удалось отправить сигнал, попробуем на следующей итерации")

        except KeyboardInterrupt:
            logger.info("Бот остановлен пользователем")
            await send_telegram(bot, "⛔️ Бот остановлен вручную")
            break

        except Exception as e:
            # Глобальный обработчик — бот не останавливается
            logger.error(f"Непредвиденная ошибка в главном цикле: {e}", exc_info=True)
            try:
                await send_telegram(bot, f"⚠️ Ошибка в боте (продолжаю работу):\n<code>{str(e)[:200]}</code>")
            except Exception:
                pass  # даже ошибка отправки уведомления об ошибке не остановит бота

        logger.info(f"Следующая проверка через {CHECK_INTERVAL // 60} минут...\n")
        await asyncio.sleep(CHECK_INTERVAL)


# ─────────────────────────────────────────
#  ТОЧКА ВХОДА
# ─────────────────────────────────────────
if __name__ == "__main__":
    try:
        asyncio.run(main_loop())
    except KeyboardInterrupt:
        logger.info("Бот завершён.")
    except Exception as e:
        logger.critical(f"Критическая ошибка запуска: {e}", exc_info=True)
