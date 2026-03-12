"""
Numba-accelerated kernels for backtest feature generation and simulation.

These kernels are used only in the historical backtest path. The live paper
trader keeps the Python object model for simpler incremental operation.
"""
import math
import os

import numpy as np
from numba import njit

from .factors import NUM_FACTORS


NUMBA_CACHE_ENABLED = os.getenv("MHF_NUMBA_CACHE", "").lower() in {"1", "true", "yes"}


def _mhf_njit(*args, **kwargs):
    kwargs.setdefault("cache", NUMBA_CACHE_ENABLED)
    return njit(*args, **kwargs)


TOKEN_TB_PLUS = 1
TOKEN_TS_MINUS = 2
TOKEN_AQ_MINUS = 3
TOKEN_AQ_PLUS = 4
TOKEN_AU = 5
TOKEN_AD = 6
TOKEN_BQ_MINUS = 7
TOKEN_BQ_PLUS = 8
TOKEN_BU = 9
TOKEN_BD = 10

REASON_NONE = 0
REASON_TP = 1
REASON_SL = 2
REASON_TIMEOUT = 3
REASON_SIGNAL_REVERSAL = 4
REASON_SPREAD_WIDENED = 5
REASON_EOD = 6

REGIME_MID = 0
REGIME_EARLY = 1
REGIME_LATE = 2

MOTIF_CAPACITY = 64
TRADE_TIME_CAPACITY = 512
MARKET_DURATION_NS = 23400_000_000_000  # 6.5 hours in nanoseconds


@_mhf_njit()
def _ema_update_scalar(value, last_ns, new_val, ts_ns, decay_const):
    if last_ns > 0 and ts_ns > last_ns:
        dt = ts_ns - last_ns
        alpha = 1.0 - math.exp(-decay_const * dt)
        value = value + alpha * (new_val - value)
    else:
        value = new_val
    return value, ts_ns


@_mhf_njit()
def _ema_add_impulse_scalar(value, last_ns, impulse, ts_ns, decay_const):
    if last_ns > 0 and ts_ns > last_ns:
        dt = ts_ns - last_ns
        value = value * math.exp(-decay_const * dt)
    value += impulse
    return value, ts_ns


@_mhf_njit()
def _ema_get_decayed_scalar(value, last_ns, ts_ns, decay_const):
    if last_ns > 0 and ts_ns > last_ns:
        dt = ts_ns - last_ns
        return value * math.exp(-decay_const * dt)
    return value


@_mhf_njit()
def _multiscale_update(values, last_ns, new_val, ts_ns, decay_consts):
    for j in range(values.shape[0]):
        values[j], last_ns[j] = _ema_update_scalar(
            values[j], last_ns[j], new_val, ts_ns, decay_consts[j]
        )


@_mhf_njit()
def _multiscale_add_impulse(values, last_ns, impulse, ts_ns, decay_consts):
    for j in range(values.shape[0]):
        values[j], last_ns[j] = _ema_add_impulse_scalar(
            values[j], last_ns[j], impulse, ts_ns, decay_consts[j]
        )


@_mhf_njit()
def _multiscale_decayed(values, last_ns, ts_ns, decay_consts):
    out = np.empty(values.shape[0], dtype=np.float64)
    for j in range(values.shape[0]):
        out[j] = _ema_get_decayed_scalar(values[j], last_ns[j], ts_ns, decay_consts[j])
    return out


@_mhf_njit()
def _motif_push(tokens, token_ts, token, ts_ns, count):
    if count < MOTIF_CAPACITY:
        tokens[count] = token
        token_ts[count] = ts_ns
        return count + 1
    for i in range(MOTIF_CAPACITY - 1):
        tokens[i] = tokens[i + 1]
        token_ts[i] = token_ts[i + 1]
    tokens[MOTIF_CAPACITY - 1] = token
    token_ts[MOTIF_CAPACITY - 1] = ts_ns
    return MOTIF_CAPACITY


@_mhf_njit()
def _count_bigram(tokens, token_ts, count, a, b, cutoff_ns):
    total = 0
    for i in range(count - 1):
        if token_ts[i] < cutoff_ns:
            continue
        if tokens[i] == a and tokens[i + 1] == b:
            total += 1
    return total


@_mhf_njit()
def _motif_scores(tokens, token_ts, count, ts_ns, spread_ticks):
    cutoff = ts_ns - 3_000_000_000
    buy_ft = (
        _count_bigram(tokens, token_ts, count, TOKEN_TB_PLUS, TOKEN_AQ_MINUS, cutoff)
        + 2.0 * _count_bigram(tokens, token_ts, count, TOKEN_TB_PLUS, TOKEN_AU, cutoff)
    ) / spread_ticks
    buy_fail = _count_bigram(tokens, token_ts, count, TOKEN_TB_PLUS, TOKEN_AQ_PLUS, cutoff) / spread_ticks
    sell_ft = (
        _count_bigram(tokens, token_ts, count, TOKEN_TS_MINUS, TOKEN_BQ_MINUS, cutoff)
        + 2.0 * _count_bigram(tokens, token_ts, count, TOKEN_TS_MINUS, TOKEN_BD, cutoff)
    ) / spread_ticks
    sell_fail = _count_bigram(tokens, token_ts, count, TOKEN_TS_MINUS, TOKEN_BQ_PLUS, cutoff) / spread_ticks
    return buy_ft, buy_fail, buy_ft - buy_fail, sell_ft - sell_fail


@_mhf_njit()
def _append_trade_time(trade_times, trade_time_count, ts_ns):
    if trade_time_count < TRADE_TIME_CAPACITY:
        trade_times[trade_time_count] = ts_ns
        return trade_time_count + 1
    for i in range(TRADE_TIME_CAPACITY - 1):
        trade_times[i] = trade_times[i + 1]
    trade_times[TRADE_TIME_CAPACITY - 1] = ts_ns
    return TRADE_TIME_CAPACITY


@_mhf_njit()
def _clean_trade_times(trade_times, trade_time_count, ts_ns):
    cutoff = ts_ns - 60_000_000_000
    keep_from = 0
    while keep_from < trade_time_count and trade_times[keep_from] < cutoff:
        keep_from += 1
    if keep_from == 0:
        return trade_time_count
    new_count = trade_time_count - keep_from
    for i in range(new_count):
        trade_times[i] = trade_times[i + keep_from]
    return new_count


@_mhf_njit()
def _fill_factor_row(
    row,
    ts_ns,
    tick_size,
    spread,
    mp_values,
    mp_last_ns,
    qtilt_values,
    qtilt_last_ns,
    signed_qs_values,
    signed_qs_last_ns,
    refresh_bid_values,
    refresh_bid_last_ns,
    refresh_ask_values,
    refresh_ask_last_ns,
    qrev_up_val,
    qrev_up_last_ns,
    qrev_down_val,
    qrev_down_last_ns,
    qrev_spread_widen_val,
    qrev_spread_widen_last_ns,
    qrev_spread_tighten_val,
    qrev_spread_tighten_last_ns,
    quote_event_intensity_val,
    quote_event_intensity_last_ns,
    buy_vol_values,
    buy_vol_last_ns,
    sell_vol_values,
    sell_vol_last_ns,
    buy_count_values,
    buy_count_last_ns,
    sell_count_values,
    sell_count_last_ns,
    trade_gap_ema_val,
    trade_gap_var_val,
    quote_gap_ema_val,
    quote_gap_var_val,
    last_trade_ns,
    last_quote_ns,
    ask_initial_sz,
    bid_initial_sz,
    cum_buy_vol_same_ask,
    cum_sell_vol_same_bid,
    ask_refresh_sz_same,
    bid_refresh_sz_same,
    tokens,
    token_ts,
    token_count,
    tight_spread_count_val,
    tight_spread_count_last_ns,
    total_quote_count_val,
    total_quote_count_last_ns,
    quote_move_sq_val,
    last_price_move_ns,
    ema_decay_consts,
    qrev_decay_const,
    tight_decay_const,
    gap_eps,
    intraday_frac,
    session_drift_ticks,
    realized_vol_30s_val,
    spread_ema_val,
):
    spread_ticks = max(spread / tick_size, 1.0)

    mp = _multiscale_decayed(mp_values, mp_last_ns, ts_ns, ema_decay_consts)
    row[0] = mp[0]
    row[1] = mp[1]
    row[2] = mp[2]
    row[3] = mp[0] - mp[1]
    row[4] = 1.0 if (
        (mp[0] > 0.0 and mp[1] > 0.0 and mp[2] > 0.0)
        or (mp[0] < 0.0 and mp[1] < 0.0 and mp[2] < 0.0)
    ) else 0.0

    qtilt = _multiscale_decayed(qtilt_values, qtilt_last_ns, ts_ns, ema_decay_consts)
    row[5] = qtilt[0]
    row[6] = qtilt[1]
    row[7] = qtilt[2]
    row[8] = qtilt[0] - qtilt[1]
    row[9] = 1.0 if (
        (qtilt[0] > 0.0 and qtilt[1] > 0.0 and qtilt[2] > 0.0)
        or (qtilt[0] < 0.0 and qtilt[1] < 0.0 and qtilt[2] < 0.0)
    ) else 0.0

    signed_qs = _multiscale_decayed(signed_qs_values, signed_qs_last_ns, ts_ns, ema_decay_consts)
    row[10] = signed_qs[0] / spread_ticks
    row[11] = signed_qs[1] / spread_ticks
    row[12] = signed_qs[2] / spread_ticks

    row[13] = cum_buy_vol_same_ask / ask_initial_sz if ask_initial_sz > 0 else 0.0
    row[14] = cum_sell_vol_same_bid / bid_initial_sz if bid_initial_sz > 0 else 0.0

    refresh_bid = _multiscale_decayed(refresh_bid_values, refresh_bid_last_ns, ts_ns, ema_decay_consts)
    refresh_ask = _multiscale_decayed(refresh_ask_values, refresh_ask_last_ns, ts_ns, ema_decay_consts)
    row[15] = refresh_bid[0] - refresh_ask[0]
    row[16] = refresh_bid[1] - refresh_ask[1]
    row[17] = refresh_bid[2] - refresh_ask[2]

    row[18] = cum_buy_vol_same_ask / (1.0 + ask_refresh_sz_same)
    row[19] = cum_sell_vol_same_bid / (1.0 + bid_refresh_sz_same)

    buy_vol = _multiscale_decayed(buy_vol_values, buy_vol_last_ns, ts_ns, ema_decay_consts)
    sell_vol = _multiscale_decayed(sell_vol_values, sell_vol_last_ns, ts_ns, ema_decay_consts)
    buy_count = _multiscale_decayed(buy_count_values, buy_count_last_ns, ts_ns, ema_decay_consts)
    sell_count = _multiscale_decayed(sell_count_values, sell_count_last_ns, ts_ns, ema_decay_consts)

    row[20] = (buy_vol[0] - sell_vol[0]) / (buy_vol[0] + sell_vol[0] + gap_eps)
    row[21] = (buy_vol[1] - sell_vol[1]) / (buy_vol[1] + sell_vol[1] + gap_eps)
    row[22] = (buy_vol[2] - sell_vol[2]) / (buy_vol[2] + sell_vol[2] + gap_eps)
    row[23] = (buy_count[0] - sell_count[0]) / (buy_count[0] + sell_count[0] + gap_eps)
    row[24] = (buy_count[1] - sell_count[1]) / (buy_count[1] + sell_count[1] + gap_eps)
    row[25] = (buy_count[2] - sell_count[2]) / (buy_count[2] + sell_count[2] + gap_eps)

    row[26] = _ema_get_decayed_scalar(qrev_up_val, qrev_up_last_ns, ts_ns, qrev_decay_const)
    row[27] = _ema_get_decayed_scalar(qrev_down_val, qrev_down_last_ns, ts_ns, qrev_decay_const)
    row[28] = _ema_get_decayed_scalar(
        qrev_spread_widen_val, qrev_spread_widen_last_ns, ts_ns, qrev_decay_const
    )
    row[29] = _ema_get_decayed_scalar(
        qrev_spread_tighten_val, qrev_spread_tighten_last_ns, ts_ns, qrev_decay_const
    )

    quote_intensity = _ema_get_decayed_scalar(
        quote_event_intensity_val, quote_event_intensity_last_ns, ts_ns, qrev_decay_const
    )
    row[30] = (buy_count[0] + sell_count[0]) / (quote_intensity + gap_eps)

    trade_gap_std = max(math.sqrt(max(trade_gap_var_val, 0.0)), gap_eps)
    quote_gap_std = max(math.sqrt(max(quote_gap_var_val, 0.0)), gap_eps)
    if last_trade_ns > 0:
        current_trade_gap = (ts_ns - last_trade_ns) / 1e6
        row[31] = (current_trade_gap - trade_gap_ema_val) / trade_gap_std
    else:
        row[31] = 0.0
    if last_quote_ns > 0:
        current_quote_gap = (ts_ns - last_quote_ns) / 1e6
        row[32] = (current_quote_gap - quote_gap_ema_val) / quote_gap_std
    else:
        row[32] = 0.0

    buy_ft, buy_fail, motif_net_buy, motif_net_sell = _motif_scores(
        tokens, token_ts, token_count, ts_ns, spread_ticks
    )
    row[33] = buy_ft
    row[34] = buy_fail
    row[35] = motif_net_buy
    row[36] = motif_net_sell

    tight_count = _ema_get_decayed_scalar(
        tight_spread_count_val, tight_spread_count_last_ns, ts_ns, tight_decay_const
    )
    total_count = _ema_get_decayed_scalar(
        total_quote_count_val, total_quote_count_last_ns, ts_ns, tight_decay_const
    )
    row[37] = tight_count / (total_count + gap_eps)

    row[38] = math.sqrt(max(quote_move_sq_val, 0.0)) / max(spread, tick_size)
    row[39] = 0.0
    row[40] = (ts_ns - last_price_move_ns) / 1e6 if last_price_move_ns > 0 else 10000.0

    # F19-F22: Regime context
    row[41] = intraday_frac
    row[42] = session_drift_ticks
    row[43] = math.sqrt(max(realized_vol_30s_val, 0.0)) / tick_size
    row[44] = spread / max(spread_ema_val, tick_size)

    # Interaction features (cross-terms from already-computed values)
    row[45] = row[0] * row[43]   # ix_mp_x_vol:       mp_fast × vol_30s
    row[46] = row[0] * row[41]   # ix_mp_x_intraday:  mp_fast × intraday_frac
    row[47] = row[20] * row[44]  # ix_flow_x_spread:  flow_imb_fast × spread_ema_ratio
    row[48] = row[5] * row[42]   # ix_qtilt_x_drift:  qtilt_fast × session_drift
    row[49] = row[0] * row[20]   # ix_mp_x_flow:      mp_fast × flow_imb_fast
    row[50] = row[13] - row[14]  # ix_depletion_imb:   ask_depl - bid_depl
    row[51] = row[0] * row[37]   # ix_mp_x_tight:     mp_fast × tight_spread_frac
    row[52] = row[20] * row[43]  # ix_flow_x_vol:     flow_imb_fast × vol_30s


@_mhf_njit()
def compute_factor_matrix_for_day(
    ts,
    event_is_quote,
    bp,
    ap,
    bs,
    as_,
    p,
    s,
    sign,
    tick_size,
    ema_fast_ms,
    ema_mid_ms,
    ema_slow_ms,
    decision_cooldown_ns=200_000_000,
):
    n = len(ts)
    is_quote = np.zeros(n, dtype=np.int8)

    if n == 0:
        return np.zeros((0, NUM_FACTORS), dtype=np.float64), np.zeros(0, dtype=np.int64), is_quote

    ema_halflife_ns = np.array(
        [ema_fast_ms * 1e6, ema_mid_ms * 1e6, ema_slow_ms * 1e6], dtype=np.float64
    )
    ema_decay_consts = np.log(2.0) / ema_halflife_ns
    qrev_decay_const = math.log(2.0) / (ema_fast_ms * 1e6)
    tight_decay_const = math.log(2.0) / (3000.0 * 1e6)
    gap_eps = 1e-9

    day_span_ns = ts[n - 1] - ts[0]
    max_decisions = min(n, int(day_span_ns // decision_cooldown_ns) + 4096)
    if max_decisions <= 0:
        max_decisions = min(n, 4096)

    factor_mat = np.zeros((max_decisions, NUM_FACTORS), dtype=np.float64)
    decision_idx = np.zeros(max_decisions, dtype=np.int64)
    decision_count = 0

    bid_px = 0.0
    ask_px = 0.0
    bid_sz = 0
    ask_sz = 0
    prev_bid_px = 0.0
    prev_ask_px = 0.0
    prev_bid_sz = 0
    prev_ask_sz = 0
    spread = 0.0
    mid = 0.0
    prev_mid = 0.0

    # Regime context (F19-F22)
    open_mid = 0.0
    day_start_ns = 0
    realized_vol_30s_val = 0.0
    realized_vol_30s_last_ns = 0
    spread_ema_val = 0.0
    spread_ema_last_ns = 0
    vol_30s_decay_const = math.log(2.0) / (30000.0 * 1e6)

    mp_values = np.zeros(3, dtype=np.float64)
    mp_last_ns = np.zeros(3, dtype=np.int64)
    qtilt_values = np.zeros(3, dtype=np.float64)
    qtilt_last_ns = np.zeros(3, dtype=np.int64)
    signed_qs_values = np.zeros(3, dtype=np.float64)
    signed_qs_last_ns = np.zeros(3, dtype=np.int64)
    refresh_bid_values = np.zeros(3, dtype=np.float64)
    refresh_bid_last_ns = np.zeros(3, dtype=np.int64)
    refresh_ask_values = np.zeros(3, dtype=np.float64)
    refresh_ask_last_ns = np.zeros(3, dtype=np.int64)
    buy_vol_values = np.zeros(3, dtype=np.float64)
    buy_vol_last_ns = np.zeros(3, dtype=np.int64)
    sell_vol_values = np.zeros(3, dtype=np.float64)
    sell_vol_last_ns = np.zeros(3, dtype=np.int64)
    buy_count_values = np.zeros(3, dtype=np.float64)
    buy_count_last_ns = np.zeros(3, dtype=np.int64)
    sell_count_values = np.zeros(3, dtype=np.float64)
    sell_count_last_ns = np.zeros(3, dtype=np.int64)

    qrev_up_val = 0.0
    qrev_up_last_ns = 0
    qrev_down_val = 0.0
    qrev_down_last_ns = 0
    qrev_spread_widen_val = 0.0
    qrev_spread_widen_last_ns = 0
    qrev_spread_tighten_val = 0.0
    qrev_spread_tighten_last_ns = 0
    quote_event_intensity_val = 0.0
    quote_event_intensity_last_ns = 0
    trade_gap_ema_val = 0.0
    trade_gap_ema_last_ns = 0
    trade_gap_var_val = 0.0
    trade_gap_var_last_ns = 0
    quote_gap_ema_val = 0.0
    quote_gap_ema_last_ns = 0
    quote_gap_var_val = 0.0
    quote_gap_var_last_ns = 0
    tight_spread_count_val = 0.0
    tight_spread_count_last_ns = 0
    total_quote_count_val = 0.0
    total_quote_count_last_ns = 0
    quote_move_sq_val = 0.0
    quote_move_sq_last_ns = 0
    last_trade_ns = 0
    last_quote_ns = 0
    last_price_move_ns = 0
    last_decision_ns = 0

    ask_level = 0.0
    bid_level = 0.0
    ask_initial_sz = 0
    bid_initial_sz = 0
    cum_buy_vol_same_ask = 0.0
    cum_sell_vol_same_bid = 0.0
    ask_refresh_sz_same = 0.0
    bid_refresh_sz_same = 0.0

    tokens = np.zeros(MOTIF_CAPACITY, dtype=np.int8)
    token_ts = np.zeros(MOTIF_CAPACITY, dtype=np.int64)
    token_count = 0

    for i in range(n):
        ts_ns = ts[i]
        bid_up = False
        bid_down = False
        ask_up = False
        ask_down = False

        if event_is_quote[i] == 1:
            is_quote[i] = 1
            b = bp[i]
            a = ap[i]
            if math.isnan(b) or math.isnan(a):
                continue

            prev_bid_px = bid_px
            prev_ask_px = ask_px
            prev_bid_sz = bid_sz
            prev_ask_sz = ask_sz

            bid_px = b
            ask_px = a
            bid_sz = int(bs[i])
            ask_sz = int(as_[i])
            spread = ask_px - bid_px
            mid = (bid_px + ask_px) / 2.0

            total_sz = bid_sz + ask_sz
            if total_sz > 0:
                microprice = (ask_px * bid_sz + bid_px * ask_sz) / total_sz
            else:
                microprice = mid
            mp_disp = (microprice - mid) / max(spread, tick_size)
            _multiscale_update(mp_values, mp_last_ns, mp_disp, ts_ns, ema_decay_consts)

            eps = tick_size * 0.5
            bid_up = (bid_px - prev_bid_px) > eps
            bid_down = (prev_bid_px - bid_px) > eps
            ask_up = (ask_px - prev_ask_px) > eps
            ask_down = (prev_ask_px - ask_px) > eps

            bid_same = abs(bid_px - prev_bid_px) < eps
            ask_same = abs(ask_px - prev_ask_px) < eps
            bid_refresh = bid_same and (bid_sz > prev_bid_sz)
            bid_deplete = bid_same and (bid_sz < prev_bid_sz)
            ask_refresh = ask_same and (ask_sz > prev_ask_sz)
            ask_deplete = ask_same and (ask_sz < prev_ask_sz)
            bid_refresh_sz = (bid_sz - prev_bid_sz) if bid_refresh else 0
            ask_refresh_sz = (ask_sz - prev_ask_sz) if ask_refresh else 0

            if abs(spread - tick_size) < eps:
                tilt = math.log((bid_sz + 1.0) / (ask_sz + 1.0))
                _multiscale_update(qtilt_values, qtilt_last_ns, tilt, ts_ns, ema_decay_consts)

            signed_score = 0.0
            if bid_up:
                signed_score += 1.0
            if ask_up:
                signed_score += 1.0
            if bid_down:
                signed_score -= 1.0
            if ask_down:
                signed_score -= 1.0
            if bid_refresh:
                signed_score += 0.5
            if ask_refresh:
                signed_score -= 0.5
            if bid_deplete:
                signed_score -= 0.3
            if ask_deplete:
                signed_score += 0.3
            _multiscale_add_impulse(signed_qs_values, signed_qs_last_ns, signed_score, ts_ns, ema_decay_consts)

            if bid_refresh:
                _multiscale_add_impulse(refresh_bid_values, refresh_bid_last_ns, float(bid_refresh_sz), ts_ns, ema_decay_consts)
            if ask_refresh:
                _multiscale_add_impulse(refresh_ask_values, refresh_ask_last_ns, float(ask_refresh_sz), ts_ns, ema_decay_consts)

            if bid_up or ask_up:
                qrev_up_val, qrev_up_last_ns = _ema_add_impulse_scalar(
                    qrev_up_val, qrev_up_last_ns, 1.0, ts_ns, qrev_decay_const
                )
            if bid_down or ask_down:
                qrev_down_val, qrev_down_last_ns = _ema_add_impulse_scalar(
                    qrev_down_val, qrev_down_last_ns, 1.0, ts_ns, qrev_decay_const
                )

            prev_spread = (prev_ask_px - prev_bid_px) if prev_ask_px > 0 else spread
            if spread > prev_spread + eps:
                qrev_spread_widen_val, qrev_spread_widen_last_ns = _ema_add_impulse_scalar(
                    qrev_spread_widen_val, qrev_spread_widen_last_ns, 1.0, ts_ns, qrev_decay_const
                )
            elif spread < prev_spread - eps:
                qrev_spread_tighten_val, qrev_spread_tighten_last_ns = _ema_add_impulse_scalar(
                    qrev_spread_tighten_val, qrev_spread_tighten_last_ns, 1.0, ts_ns, qrev_decay_const
                )

            quote_event_intensity_val, quote_event_intensity_last_ns = _ema_add_impulse_scalar(
                quote_event_intensity_val, quote_event_intensity_last_ns, 1.0, ts_ns, qrev_decay_const
            )

            if last_quote_ns > 0:
                gap_ms = (ts_ns - last_quote_ns) / 1e6
                prev_mean = quote_gap_ema_val
                quote_gap_ema_val, quote_gap_ema_last_ns = _ema_update_scalar(
                    quote_gap_ema_val, quote_gap_ema_last_ns, gap_ms, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
                diff = gap_ms - prev_mean
                quote_gap_var_val, quote_gap_var_last_ns = _ema_update_scalar(
                    quote_gap_var_val, quote_gap_var_last_ns, diff * diff, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
            last_quote_ns = ts_ns

            total_quote_count_val, total_quote_count_last_ns = _ema_add_impulse_scalar(
                total_quote_count_val, total_quote_count_last_ns, 1.0, ts_ns, tight_decay_const
            )
            if abs(spread - tick_size) < eps:
                tight_spread_count_val, tight_spread_count_last_ns = _ema_add_impulse_scalar(
                    tight_spread_count_val, tight_spread_count_last_ns, 1.0, ts_ns, tight_decay_const
                )

            if prev_mid > 0.0:
                dm = mid - prev_mid
                quote_move_sq_val, quote_move_sq_last_ns = _ema_update_scalar(
                    quote_move_sq_val, quote_move_sq_last_ns, dm * dm, ts_ns, math.log(2.0) / (2000.0 * 1e6)
                )
                realized_vol_30s_val, realized_vol_30s_last_ns = _ema_update_scalar(
                    realized_vol_30s_val, realized_vol_30s_last_ns, dm * dm, ts_ns, vol_30s_decay_const
                )
            prev_mid = mid
            if open_mid == 0.0 and mid > 0.0:
                open_mid = mid
                day_start_ns = ts_ns
            if spread > 0.0:
                spread_ema_val, spread_ema_last_ns = _ema_update_scalar(
                    spread_ema_val, spread_ema_last_ns, spread, ts_ns, vol_30s_decay_const
                )

            if bid_up or bid_down or ask_up or ask_down:
                last_price_move_ns = ts_ns

            if abs(ask_px - ask_level) > eps:
                ask_level = ask_px
                ask_initial_sz = ask_sz
                cum_buy_vol_same_ask = 0.0
                ask_refresh_sz_same = 0.0
            elif ask_sz > prev_ask_sz:
                ask_refresh_sz_same += (ask_sz - prev_ask_sz)

            if abs(bid_px - bid_level) > eps:
                bid_level = bid_px
                bid_initial_sz = bid_sz
                cum_sell_vol_same_bid = 0.0
                bid_refresh_sz_same = 0.0
            elif bid_sz > prev_bid_sz:
                bid_refresh_sz_same += (bid_sz - prev_bid_sz)

            if ask_up:
                token_count = _motif_push(tokens, token_ts, TOKEN_AU, ts_ns, token_count)
            if ask_down:
                token_count = _motif_push(tokens, token_ts, TOKEN_AD, ts_ns, token_count)
            if bid_up:
                token_count = _motif_push(tokens, token_ts, TOKEN_BU, ts_ns, token_count)
            if bid_down:
                token_count = _motif_push(tokens, token_ts, TOKEN_BD, ts_ns, token_count)
            if ask_deplete:
                token_count = _motif_push(tokens, token_ts, TOKEN_AQ_MINUS, ts_ns, token_count)
            if ask_refresh:
                token_count = _motif_push(tokens, token_ts, TOKEN_AQ_PLUS, ts_ns, token_count)
            if bid_deplete:
                token_count = _motif_push(tokens, token_ts, TOKEN_BQ_MINUS, ts_ns, token_count)
            if bid_refresh:
                token_count = _motif_push(tokens, token_ts, TOKEN_BQ_PLUS, ts_ns, token_count)

        else:
            pr = p[i]
            size = int(s[i])
            sgn = int(sign[i]) if not math.isnan(sign[i]) else 0
            if math.isnan(pr) or size <= 0:
                continue

            if sgn > 0:
                _multiscale_add_impulse(buy_vol_values, buy_vol_last_ns, float(size), ts_ns, ema_decay_consts)
                _multiscale_add_impulse(buy_count_values, buy_count_last_ns, 1.0, ts_ns, ema_decay_consts)
                cum_buy_vol_same_ask += size
                token_count = _motif_push(tokens, token_ts, TOKEN_TB_PLUS, ts_ns, token_count)
            elif sgn < 0:
                _multiscale_add_impulse(sell_vol_values, sell_vol_last_ns, float(size), ts_ns, ema_decay_consts)
                _multiscale_add_impulse(sell_count_values, sell_count_last_ns, 1.0, ts_ns, ema_decay_consts)
                cum_sell_vol_same_bid += size
                token_count = _motif_push(tokens, token_ts, TOKEN_TS_MINUS, ts_ns, token_count)

            if last_trade_ns > 0:
                gap_ms = (ts_ns - last_trade_ns) / 1e6
                prev_mean = trade_gap_ema_val
                trade_gap_ema_val, trade_gap_ema_last_ns = _ema_update_scalar(
                    trade_gap_ema_val, trade_gap_ema_last_ns, gap_ms, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
                diff = gap_ms - prev_mean
                trade_gap_var_val, trade_gap_var_last_ns = _ema_update_scalar(
                    trade_gap_var_val, trade_gap_var_last_ns, diff * diff, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
            last_trade_ns = ts_ns

        spread_ticks = max(spread / tick_size, 1.0)
        _, _, motif_net_buy, motif_net_sell = _motif_scores(tokens, token_ts, token_count, ts_ns, spread_ticks)
        motif_score = motif_net_buy - motif_net_sell

        if ts_ns - last_decision_ns < decision_cooldown_ns:
            continue

        buy_vol_fast = _ema_get_decayed_scalar(buy_vol_values[0], buy_vol_last_ns[0], ts_ns, ema_decay_consts[0])
        sell_vol_fast = _ema_get_decayed_scalar(sell_vol_values[0], sell_vol_last_ns[0], ts_ns, ema_decay_consts[0])
        should_decide = bid_up or bid_down or ask_up or ask_down
        if not should_decide and (buy_vol_fast > 5.0 or sell_vol_fast > 5.0):
            should_decide = True
        if not should_decide and abs(motif_score) > 2.0:
            should_decide = True
        if not should_decide and (ts_ns - last_decision_ns > 500_000_000):
            should_decide = True
        if not should_decide:
            continue

        if decision_count >= factor_mat.shape[0]:
            break

        _intraday_frac = min(1.0, max(0.0, (ts_ns - day_start_ns) / MARKET_DURATION_NS)) if day_start_ns > 0 else 0.0
        _session_drift = (mid - open_mid) / tick_size if open_mid > 0.0 else 0.0
        _fill_factor_row(
            factor_mat[decision_count],
            ts_ns,
            tick_size,
            spread,
            mp_values,
            mp_last_ns,
            qtilt_values,
            qtilt_last_ns,
            signed_qs_values,
            signed_qs_last_ns,
            refresh_bid_values,
            refresh_bid_last_ns,
            refresh_ask_values,
            refresh_ask_last_ns,
            qrev_up_val,
            qrev_up_last_ns,
            qrev_down_val,
            qrev_down_last_ns,
            qrev_spread_widen_val,
            qrev_spread_widen_last_ns,
            qrev_spread_tighten_val,
            qrev_spread_tighten_last_ns,
            quote_event_intensity_val,
            quote_event_intensity_last_ns,
            buy_vol_values,
            buy_vol_last_ns,
            sell_vol_values,
            sell_vol_last_ns,
            buy_count_values,
            buy_count_last_ns,
            sell_count_values,
            sell_count_last_ns,
            trade_gap_ema_val,
            trade_gap_var_val,
            quote_gap_ema_val,
            quote_gap_var_val,
            last_trade_ns,
            last_quote_ns,
            ask_initial_sz,
            bid_initial_sz,
            cum_buy_vol_same_ask,
            cum_sell_vol_same_bid,
            ask_refresh_sz_same,
            bid_refresh_sz_same,
            tokens,
            token_ts,
            token_count,
            tight_spread_count_val,
            tight_spread_count_last_ns,
            total_quote_count_val,
            total_quote_count_last_ns,
            quote_move_sq_val,
            last_price_move_ns,
            ema_decay_consts,
            qrev_decay_const,
            tight_decay_const,
            gap_eps,
            _intraday_frac,
            _session_drift,
            realized_vol_30s_val,
            spread_ema_val,
        )
        decision_idx[decision_count] = i
        decision_count += 1
        last_decision_ns = ts_ns

    return factor_mat[:decision_count], decision_idx[:decision_count], is_quote


@_mhf_njit()
def _sigmoid(x):
    x = min(50.0, max(-50.0, x))
    return 1.0 / (1.0 + math.exp(-x))


@_mhf_njit()
def _linear_predict(row, coef, intercept, mean, scale):
    score = intercept
    for j in range(row.shape[0]):
        # Clip to [-10, 10] to match prepare_features, replace NaN with 0
        val = row[j]
        if val != val:  # NaN check in numba
            val = 0.0
        elif val > 10.0:
            val = 10.0
        elif val < -10.0:
            val = -10.0
        score += ((val - mean[j]) / scale[j]) * coef[j]
    return _sigmoid(score)


@_mhf_njit()
def simulate_linear_day(
    ts,
    event_is_quote,
    regime_codes,
    bp,
    ap,
    bs,
    as_,
    p,
    s,
    sign,
    tick_size,
    ema_fast_ms,
    ema_mid_ms,
    ema_slow_ms,
    long_coef,
    long_intercept,
    long_mean,
    long_scale,
    short_coef,
    short_intercept,
    short_mean,
    short_scale,
    opportunity_threshold,
    edge_threshold,
    tight_spread_frac_min,
    vol_over_spread_min,
    max_hold_ns,
    cooldown_ns,
    exec_tp_ticks,
    exec_sl_ticks,
    max_position,
    max_spread_to_trade,
    max_trades_per_minute,
    max_consecutive_losses,
    max_daily_loss_ticks,
    decision_start_idx=0,
    precomp_p_long=np.zeros(0, dtype=np.float64),
    precomp_p_short=np.zeros(0, dtype=np.float64),
):
    n = len(ts)
    if n == 0:
        return (
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int64),
            np.zeros(0, dtype=np.int8),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int32),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.float64),
            np.zeros(0, dtype=np.int8),
        )

    ema_halflife_ns = np.array(
        [ema_fast_ms * 1e6, ema_mid_ms * 1e6, ema_slow_ms * 1e6], dtype=np.float64
    )
    ema_decay_consts = np.log(2.0) / ema_halflife_ns
    qrev_decay_const = math.log(2.0) / (ema_fast_ms * 1e6)
    tight_decay_const = math.log(2.0) / (3000.0 * 1e6)
    gap_eps = 1e-9
    decision_cooldown_ns = 200_000_000

    day_span_ns = ts[n - 1] - ts[0]
    max_records = min(n, int(day_span_ns // decision_cooldown_ns) + 4096)
    if max_records <= 0:
        max_records = min(n, 4096)

    entry_times = np.zeros(max_records, dtype=np.int64)
    exit_times = np.zeros(max_records, dtype=np.int64)
    sides = np.zeros(max_records, dtype=np.int8)
    entry_prices = np.zeros(max_records, dtype=np.float64)
    exit_prices = np.zeros(max_records, dtype=np.float64)
    pnl_ticks = np.zeros(max_records, dtype=np.float64)
    sizes = np.zeros(max_records, dtype=np.int32)
    p_longs = np.zeros(max_records, dtype=np.float64)
    p_shorts = np.zeros(max_records, dtype=np.float64)
    opportunities = np.zeros(max_records, dtype=np.float64)
    edges = np.zeros(max_records, dtype=np.float64)
    reasons = np.zeros(max_records, dtype=np.int8)
    trade_count = 0

    bid_px = 0.0
    ask_px = 0.0
    bid_sz = 0
    ask_sz = 0
    prev_bid_px = 0.0
    prev_ask_px = 0.0
    prev_bid_sz = 0
    prev_ask_sz = 0
    spread = 0.0
    mid = 0.0
    prev_mid = 0.0

    mp_values = np.zeros(3, dtype=np.float64)
    mp_last_ns = np.zeros(3, dtype=np.int64)
    qtilt_values = np.zeros(3, dtype=np.float64)
    qtilt_last_ns = np.zeros(3, dtype=np.int64)
    signed_qs_values = np.zeros(3, dtype=np.float64)
    signed_qs_last_ns = np.zeros(3, dtype=np.int64)
    refresh_bid_values = np.zeros(3, dtype=np.float64)
    refresh_bid_last_ns = np.zeros(3, dtype=np.int64)
    refresh_ask_values = np.zeros(3, dtype=np.float64)
    refresh_ask_last_ns = np.zeros(3, dtype=np.int64)
    buy_vol_values = np.zeros(3, dtype=np.float64)
    buy_vol_last_ns = np.zeros(3, dtype=np.int64)
    sell_vol_values = np.zeros(3, dtype=np.float64)
    sell_vol_last_ns = np.zeros(3, dtype=np.int64)
    buy_count_values = np.zeros(3, dtype=np.float64)
    buy_count_last_ns = np.zeros(3, dtype=np.int64)
    sell_count_values = np.zeros(3, dtype=np.float64)
    sell_count_last_ns = np.zeros(3, dtype=np.int64)

    qrev_up_val = 0.0
    qrev_up_last_ns = 0
    qrev_down_val = 0.0
    qrev_down_last_ns = 0
    qrev_spread_widen_val = 0.0
    qrev_spread_widen_last_ns = 0
    qrev_spread_tighten_val = 0.0
    qrev_spread_tighten_last_ns = 0
    quote_event_intensity_val = 0.0
    quote_event_intensity_last_ns = 0
    trade_gap_ema_val = 0.0
    trade_gap_ema_last_ns = 0
    trade_gap_var_val = 0.0
    trade_gap_var_last_ns = 0
    quote_gap_ema_val = 0.0
    quote_gap_ema_last_ns = 0
    quote_gap_var_val = 0.0
    quote_gap_var_last_ns = 0
    tight_spread_count_val = 0.0
    tight_spread_count_last_ns = 0
    total_quote_count_val = 0.0
    total_quote_count_last_ns = 0
    quote_move_sq_val = 0.0
    quote_move_sq_last_ns = 0
    last_trade_ns = 0
    last_quote_ns = 0
    last_price_move_ns = 0
    last_decision_ns = 0

    # Regime context (F19-F22)
    open_mid = 0.0
    day_start_ns = 0
    realized_vol_30s_val = 0.0
    realized_vol_30s_last_ns = 0
    spread_ema_val = 0.0
    spread_ema_last_ns = 0
    vol_30s_decay_const = math.log(2.0) / (30000.0 * 1e6)

    ask_level = 0.0
    bid_level = 0.0
    ask_initial_sz = 0
    bid_initial_sz = 0
    cum_buy_vol_same_ask = 0.0
    cum_sell_vol_same_bid = 0.0
    ask_refresh_sz_same = 0.0
    bid_refresh_sz_same = 0.0

    tokens = np.zeros(MOTIF_CAPACITY, dtype=np.int8)
    token_ts = np.zeros(MOTIF_CAPACITY, dtype=np.int64)
    token_count = 0

    current_signal = 0
    position_side = 0
    position_entry_price = 0.0
    position_entry_time_ns = 0
    tp_price = 0.0
    sl_price = 0.0
    position_size = 0
    pending_p_long = 0.0
    pending_p_short = 0.0
    pending_opp = 0.0
    pending_edge = 0.0

    trade_times = np.zeros(TRADE_TIME_CAPACITY, dtype=np.int64)
    trade_time_count = 0
    consecutive_losses = 0
    daily_pnl_ticks = 0.0
    last_flatten_ns = 0
    factor_row = np.zeros(NUM_FACTORS, dtype=np.float64)
    decision_count = 0

    for i in range(n):
        ts_ns = ts[i]
        bid_up = False
        bid_down = False
        ask_up = False
        ask_down = False

        if event_is_quote[i] == 1:
            b = bp[i]
            a = ap[i]
            if math.isnan(b) or math.isnan(a):
                continue

            prev_bid_px = bid_px
            prev_ask_px = ask_px
            prev_bid_sz = bid_sz
            prev_ask_sz = ask_sz

            bid_px = b
            ask_px = a
            bid_sz = int(bs[i])
            ask_sz = int(as_[i])
            spread = ask_px - bid_px
            mid = (bid_px + ask_px) / 2.0

            total_sz = bid_sz + ask_sz
            if total_sz > 0:
                microprice = (ask_px * bid_sz + bid_px * ask_sz) / total_sz
            else:
                microprice = mid
            mp_disp = (microprice - mid) / max(spread, tick_size)
            _multiscale_update(mp_values, mp_last_ns, mp_disp, ts_ns, ema_decay_consts)

            eps = tick_size * 0.5
            bid_up = (bid_px - prev_bid_px) > eps
            bid_down = (prev_bid_px - bid_px) > eps
            ask_up = (ask_px - prev_ask_px) > eps
            ask_down = (prev_ask_px - ask_px) > eps

            bid_same = abs(bid_px - prev_bid_px) < eps
            ask_same = abs(ask_px - prev_ask_px) < eps
            bid_refresh = bid_same and (bid_sz > prev_bid_sz)
            bid_deplete = bid_same and (bid_sz < prev_bid_sz)
            ask_refresh = ask_same and (ask_sz > prev_ask_sz)
            ask_deplete = ask_same and (ask_sz < prev_ask_sz)
            bid_refresh_sz = (bid_sz - prev_bid_sz) if bid_refresh else 0
            ask_refresh_sz = (ask_sz - prev_ask_sz) if ask_refresh else 0

            if abs(spread - tick_size) < eps:
                tilt = math.log((bid_sz + 1.0) / (ask_sz + 1.0))
                _multiscale_update(qtilt_values, qtilt_last_ns, tilt, ts_ns, ema_decay_consts)

            signed_score = 0.0
            if bid_up:
                signed_score += 1.0
            if ask_up:
                signed_score += 1.0
            if bid_down:
                signed_score -= 1.0
            if ask_down:
                signed_score -= 1.0
            if bid_refresh:
                signed_score += 0.5
            if ask_refresh:
                signed_score -= 0.5
            if bid_deplete:
                signed_score -= 0.3
            if ask_deplete:
                signed_score += 0.3
            _multiscale_add_impulse(signed_qs_values, signed_qs_last_ns, signed_score, ts_ns, ema_decay_consts)

            if bid_refresh:
                _multiscale_add_impulse(refresh_bid_values, refresh_bid_last_ns, float(bid_refresh_sz), ts_ns, ema_decay_consts)
            if ask_refresh:
                _multiscale_add_impulse(refresh_ask_values, refresh_ask_last_ns, float(ask_refresh_sz), ts_ns, ema_decay_consts)

            if bid_up or ask_up:
                qrev_up_val, qrev_up_last_ns = _ema_add_impulse_scalar(
                    qrev_up_val, qrev_up_last_ns, 1.0, ts_ns, qrev_decay_const
                )
            if bid_down or ask_down:
                qrev_down_val, qrev_down_last_ns = _ema_add_impulse_scalar(
                    qrev_down_val, qrev_down_last_ns, 1.0, ts_ns, qrev_decay_const
                )

            prev_spread = (prev_ask_px - prev_bid_px) if prev_ask_px > 0 else spread
            if spread > prev_spread + eps:
                qrev_spread_widen_val, qrev_spread_widen_last_ns = _ema_add_impulse_scalar(
                    qrev_spread_widen_val, qrev_spread_widen_last_ns, 1.0, ts_ns, qrev_decay_const
                )
            elif spread < prev_spread - eps:
                qrev_spread_tighten_val, qrev_spread_tighten_last_ns = _ema_add_impulse_scalar(
                    qrev_spread_tighten_val, qrev_spread_tighten_last_ns, 1.0, ts_ns, qrev_decay_const
                )

            quote_event_intensity_val, quote_event_intensity_last_ns = _ema_add_impulse_scalar(
                quote_event_intensity_val, quote_event_intensity_last_ns, 1.0, ts_ns, qrev_decay_const
            )

            if last_quote_ns > 0:
                gap_ms = (ts_ns - last_quote_ns) / 1e6
                prev_mean = quote_gap_ema_val
                quote_gap_ema_val, quote_gap_ema_last_ns = _ema_update_scalar(
                    quote_gap_ema_val, quote_gap_ema_last_ns, gap_ms, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
                diff = gap_ms - prev_mean
                quote_gap_var_val, quote_gap_var_last_ns = _ema_update_scalar(
                    quote_gap_var_val, quote_gap_var_last_ns, diff * diff, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
            last_quote_ns = ts_ns

            total_quote_count_val, total_quote_count_last_ns = _ema_add_impulse_scalar(
                total_quote_count_val, total_quote_count_last_ns, 1.0, ts_ns, tight_decay_const
            )
            if abs(spread - tick_size) < eps:
                tight_spread_count_val, tight_spread_count_last_ns = _ema_add_impulse_scalar(
                    tight_spread_count_val, tight_spread_count_last_ns, 1.0, ts_ns, tight_decay_const
                )

            if prev_mid > 0.0:
                dm = mid - prev_mid
                quote_move_sq_val, quote_move_sq_last_ns = _ema_update_scalar(
                    quote_move_sq_val, quote_move_sq_last_ns, dm * dm, ts_ns, math.log(2.0) / (2000.0 * 1e6)
                )
                realized_vol_30s_val, realized_vol_30s_last_ns = _ema_update_scalar(
                    realized_vol_30s_val, realized_vol_30s_last_ns, dm * dm, ts_ns, vol_30s_decay_const
                )
            prev_mid = mid
            if open_mid == 0.0 and mid > 0.0:
                open_mid = mid
                day_start_ns = ts_ns
            if spread > 0.0:
                spread_ema_val, spread_ema_last_ns = _ema_update_scalar(
                    spread_ema_val, spread_ema_last_ns, spread, ts_ns, vol_30s_decay_const
                )

            if bid_up or bid_down or ask_up or ask_down:
                last_price_move_ns = ts_ns

            if abs(ask_px - ask_level) > eps:
                ask_level = ask_px
                ask_initial_sz = ask_sz
                cum_buy_vol_same_ask = 0.0
                ask_refresh_sz_same = 0.0
            elif ask_sz > prev_ask_sz:
                ask_refresh_sz_same += (ask_sz - prev_ask_sz)

            if abs(bid_px - bid_level) > eps:
                bid_level = bid_px
                bid_initial_sz = bid_sz
                cum_sell_vol_same_bid = 0.0
                bid_refresh_sz_same = 0.0
            elif bid_sz > prev_bid_sz:
                bid_refresh_sz_same += (bid_sz - prev_bid_sz)

            if ask_up:
                token_count = _motif_push(tokens, token_ts, TOKEN_AU, ts_ns, token_count)
            if ask_down:
                token_count = _motif_push(tokens, token_ts, TOKEN_AD, ts_ns, token_count)
            if bid_up:
                token_count = _motif_push(tokens, token_ts, TOKEN_BU, ts_ns, token_count)
            if bid_down:
                token_count = _motif_push(tokens, token_ts, TOKEN_BD, ts_ns, token_count)
            if ask_deplete:
                token_count = _motif_push(tokens, token_ts, TOKEN_AQ_MINUS, ts_ns, token_count)
            if ask_refresh:
                token_count = _motif_push(tokens, token_ts, TOKEN_AQ_PLUS, ts_ns, token_count)
            if bid_deplete:
                token_count = _motif_push(tokens, token_ts, TOKEN_BQ_MINUS, ts_ns, token_count)
            if bid_refresh:
                token_count = _motif_push(tokens, token_ts, TOKEN_BQ_PLUS, ts_ns, token_count)

        else:
            pr = p[i]
            size = int(s[i])
            sgn = int(sign[i]) if not math.isnan(sign[i]) else 0
            if math.isnan(pr) or size <= 0:
                continue

            if sgn > 0:
                _multiscale_add_impulse(buy_vol_values, buy_vol_last_ns, float(size), ts_ns, ema_decay_consts)
                _multiscale_add_impulse(buy_count_values, buy_count_last_ns, 1.0, ts_ns, ema_decay_consts)
                cum_buy_vol_same_ask += size
                token_count = _motif_push(tokens, token_ts, TOKEN_TB_PLUS, ts_ns, token_count)
            elif sgn < 0:
                _multiscale_add_impulse(sell_vol_values, sell_vol_last_ns, float(size), ts_ns, ema_decay_consts)
                _multiscale_add_impulse(sell_count_values, sell_count_last_ns, 1.0, ts_ns, ema_decay_consts)
                cum_sell_vol_same_bid += size
                token_count = _motif_push(tokens, token_ts, TOKEN_TS_MINUS, ts_ns, token_count)

            if last_trade_ns > 0:
                gap_ms = (ts_ns - last_trade_ns) / 1e6
                prev_mean = trade_gap_ema_val
                trade_gap_ema_val, trade_gap_ema_last_ns = _ema_update_scalar(
                    trade_gap_ema_val, trade_gap_ema_last_ns, gap_ms, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
                diff = gap_ms - prev_mean
                trade_gap_var_val, trade_gap_var_last_ns = _ema_update_scalar(
                    trade_gap_var_val, trade_gap_var_last_ns, diff * diff, ts_ns, math.log(2.0) / (5000.0 * 1e6)
                )
            last_trade_ns = ts_ns

        if position_side != 0:
            exit_reason = REASON_NONE
            spread_ticks = spread / tick_size if tick_size > 0 else 0.0
            if position_side > 0 and bid_px >= tp_price:
                exit_reason = REASON_TP
            elif position_side < 0 and ask_px <= tp_price:
                exit_reason = REASON_TP
            elif position_side > 0 and bid_px <= sl_price:
                exit_reason = REASON_SL
            elif position_side < 0 and ask_px >= sl_price:
                exit_reason = REASON_SL
            elif ts_ns - position_entry_time_ns > max_hold_ns:
                exit_reason = REASON_TIMEOUT
            elif current_signal != 0 and current_signal == -position_side:
                exit_reason = REASON_SIGNAL_REVERSAL
            elif spread_ticks > max_spread_to_trade * 1.5:
                exit_reason = REASON_SPREAD_WIDENED

            if exit_reason != REASON_NONE and trade_count < max_records:
                exit_px = bid_px if position_side > 0 else ask_px
                pnl = (
                    (exit_px - position_entry_price) / tick_size
                    if position_side > 0 else
                    (position_entry_price - exit_px) / tick_size
                )
                entry_times[trade_count] = position_entry_time_ns
                exit_times[trade_count] = ts_ns
                sides[trade_count] = position_side
                entry_prices[trade_count] = position_entry_price
                exit_prices[trade_count] = exit_px
                pnl_ticks[trade_count] = pnl
                sizes[trade_count] = position_size
                p_longs[trade_count] = pending_p_long
                p_shorts[trade_count] = pending_p_short
                opportunities[trade_count] = pending_opp
                edges[trade_count] = pending_edge
                reasons[trade_count] = exit_reason
                trade_count += 1

                daily_pnl_ticks += pnl
                consecutive_losses = consecutive_losses + 1 if pnl < 0 else 0
                position_side = 0
                position_size = 0
                last_flatten_ns = ts_ns
                trade_time_count = _append_trade_time(trade_times, trade_time_count, ts_ns)

        spread_ticks = max(spread / tick_size, 1.0)
        _, _, motif_net_buy, motif_net_sell = _motif_scores(tokens, token_ts, token_count, ts_ns, spread_ticks)
        motif_score = motif_net_buy - motif_net_sell

        if ts_ns - last_decision_ns < decision_cooldown_ns:
            continue

        buy_vol_fast = _ema_get_decayed_scalar(buy_vol_values[0], buy_vol_last_ns[0], ts_ns, ema_decay_consts[0])
        sell_vol_fast = _ema_get_decayed_scalar(sell_vol_values[0], sell_vol_last_ns[0], ts_ns, ema_decay_consts[0])
        should_decide = bid_up or bid_down or ask_up or ask_down
        if not should_decide and (buy_vol_fast > 5.0 or sell_vol_fast > 5.0):
            should_decide = True
        if not should_decide and abs(motif_score) > 2.0:
            should_decide = True
        if not should_decide and (ts_ns - last_decision_ns > 500_000_000):
            should_decide = True
        if not should_decide:
            continue

        _intraday_frac = min(1.0, max(0.0, (ts_ns - day_start_ns) / MARKET_DURATION_NS)) if day_start_ns > 0 else 0.0
        _session_drift = (mid - open_mid) / tick_size if open_mid > 0.0 else 0.0
        _fill_factor_row(
            factor_row,
            ts_ns,
            tick_size,
            spread,
            mp_values,
            mp_last_ns,
            qtilt_values,
            qtilt_last_ns,
            signed_qs_values,
            signed_qs_last_ns,
            refresh_bid_values,
            refresh_bid_last_ns,
            refresh_ask_values,
            refresh_ask_last_ns,
            qrev_up_val,
            qrev_up_last_ns,
            qrev_down_val,
            qrev_down_last_ns,
            qrev_spread_widen_val,
            qrev_spread_widen_last_ns,
            qrev_spread_tighten_val,
            qrev_spread_tighten_last_ns,
            quote_event_intensity_val,
            quote_event_intensity_last_ns,
            buy_vol_values,
            buy_vol_last_ns,
            sell_vol_values,
            sell_vol_last_ns,
            buy_count_values,
            buy_count_last_ns,
            sell_count_values,
            sell_count_last_ns,
            trade_gap_ema_val,
            trade_gap_var_val,
            quote_gap_ema_val,
            quote_gap_var_val,
            last_trade_ns,
            last_quote_ns,
            ask_initial_sz,
            bid_initial_sz,
            cum_buy_vol_same_ask,
            cum_sell_vol_same_bid,
            ask_refresh_sz_same,
            bid_refresh_sz_same,
            tokens,
            token_ts,
            token_count,
            tight_spread_count_val,
            tight_spread_count_last_ns,
            total_quote_count_val,
            total_quote_count_last_ns,
            quote_move_sq_val,
            last_price_move_ns,
            ema_decay_consts,
            qrev_decay_const,
            tight_decay_const,
            gap_eps,
            _intraday_frac,
            _session_drift,
            realized_vol_30s_val,
            spread_ema_val,
        )

        last_decision_ns = ts_ns
        current_decision_idx = decision_count
        decision_count += 1
        if current_decision_idx < decision_start_idx:
            current_signal = 0
            continue
        # Precomputed mode: use externally-provided predictions (LGB, etc.)
        # Linear mode: compute predictions inline from coefficients
        use_precomputed = len(precomp_p_long) > 0
        if use_precomputed and current_decision_idx < len(precomp_p_long):
            p_long_val = precomp_p_long[current_decision_idx]
            p_short_val = precomp_p_short[current_decision_idx]
        else:
            p_long_val = _linear_predict(factor_row, long_coef, long_intercept, long_mean, long_scale)
            p_short_val = _linear_predict(factor_row, short_coef, short_intercept, short_mean, short_scale)
        opportunity = p_long_val + p_short_val
        # Edge in log-odds space — must match compute_edge() used for calibration
        eps = 1e-6
        p_l = min(max(p_long_val, eps), 1.0 - eps)
        p_s = min(max(p_short_val, eps), 1.0 - eps)
        edge = math.log(p_l / (1.0 - p_l)) - math.log(p_s / (1.0 - p_s))

        if opportunity > opportunity_threshold and edge > edge_threshold:
            current_signal = 1
        elif opportunity > opportunity_threshold and edge < -edge_threshold:
            current_signal = -1
        else:
            current_signal = 0
            continue

        if position_side != 0:
            continue
        if ts_ns - last_flatten_ns < cooldown_ns:
            continue
        if spread / tick_size > max_spread_to_trade:
            continue
        if factor_row[37] < tight_spread_frac_min:
            continue
        if factor_row[38] < vol_over_spread_min:
            continue
        if regime_codes[i] == REGIME_EARLY or regime_codes[i] == REGIME_LATE:
            continue
        if consecutive_losses >= max_consecutive_losses:
            continue
        if daily_pnl_ticks <= -max_daily_loss_ticks:
            continue

        trade_time_count = _clean_trade_times(trade_times, trade_time_count, ts_ns)
        if trade_time_count >= max_trades_per_minute:
            continue

        position_side = current_signal
        position_size = max_position
        position_entry_time_ns = ts_ns
        position_entry_price = ask_px if current_signal > 0 else bid_px
        if current_signal > 0:
            tp_price = position_entry_price + exec_tp_ticks * tick_size
            sl_price = position_entry_price - exec_sl_ticks * tick_size
        else:
            tp_price = position_entry_price - exec_tp_ticks * tick_size
            sl_price = position_entry_price + exec_sl_ticks * tick_size
        pending_p_long = p_long_val
        pending_p_short = p_short_val
        pending_opp = opportunity
        pending_edge = edge
        trade_time_count = _append_trade_time(trade_times, trade_time_count, ts_ns)

    if position_side != 0 and trade_count < max_records:
        exit_px = bid_px if position_side > 0 else ask_px
        pnl = (
            (exit_px - position_entry_price) / tick_size
            if position_side > 0 else
            (position_entry_price - exit_px) / tick_size
        )
        entry_times[trade_count] = position_entry_time_ns
        exit_times[trade_count] = ts[n - 1]
        sides[trade_count] = position_side
        entry_prices[trade_count] = position_entry_price
        exit_prices[trade_count] = exit_px
        pnl_ticks[trade_count] = pnl
        sizes[trade_count] = position_size
        p_longs[trade_count] = pending_p_long
        p_shorts[trade_count] = pending_p_short
        opportunities[trade_count] = pending_opp
        edges[trade_count] = pending_edge
        reasons[trade_count] = REASON_EOD
        trade_count += 1

    return (
        entry_times[:trade_count],
        exit_times[:trade_count],
        sides[:trade_count],
        entry_prices[:trade_count],
        exit_prices[:trade_count],
        pnl_ticks[:trade_count],
        sizes[:trade_count],
        p_longs[:trade_count],
        p_shorts[:trade_count],
        opportunities[:trade_count],
        edges[:trade_count],
        reasons[:trade_count],
    )
