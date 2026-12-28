"""v4-MAIN 纯 Python 交易引擎（严格 T 日收盘确认信号、T+1 日执行）。

与 ci011001_engine_v4.py 的 simulate_v4 逐日数值完全一致（差异 0.00e+00），
额外返回门控状态矩阵用于调仓原因解释与看板同步。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import K
from .data import Dataset

MA_WIN_LIST = (15, 20, 30, 40, 60, 80)
PK_WIN_LIST = (20, 40, 60)
REBAL = 20


def simulate_v4(data: Dataset, ctx: dict, p: dict,
                fin_rate: float = 0.05, cash_rate: float = 0.02,
                fee_rate: float = 0.0002, upto_n: int | None = None) -> dict:
    n = data.N if upto_n is None else upto_n
    R = data.R[:n]
    COV = data.COV[:n]
    valid = data.valid[:n]
    PNAV = data.PNAV[:n]
    REL_VOL = data.REL_VOL[:n]
    VOLBASE = data.VOLBASE[:n]
    MA = ctx["MA"]
    HMAX = ctx["HMAX"]
    WB_ERC = ctx["WB_ERC"][:n]

    rebal = int(p["rebal_clock"])
    L = float(p["L"])
    blend = float(p["blend"])
    wb_vec = np.asarray(p["wb_vec"], dtype=float)
    w_cap = np.asarray(p["w_cap"], dtype=float)
    gross_cap = float(p["gross_cap"])

    ma_in = [int(x) for x in p["ma_in"]]
    ma_out = [int(x) for x in p["ma_out"]]
    th = np.asarray(p["th"], dtype=float)
    pk = [int(x) for x in p["pk"]]
    rma = [int(x) for x in p["rma"]]
    cool_a = [int(x) for x in p["cool"]]
    vk_a = np.asarray(p["vk"], dtype=float)
    vhyst = float(p["vhyst"])
    vcool = int(p["vcool"])
    confirm_a = [int(p["confirm"])] * K
    vol_cap = float(p["vol_cap"])
    mv_band = float(p["mv_band"])
    pdd = float(p["pdd"])
    pscale = float(p["pscale"])
    pcool = int(p["pcool"])
    pma_win = int(p["pma_win"])
    drift_hold = bool(p["drift_hold"])
    reentry_clock = bool(p["reentry_clock_only"])
    sv_clock = bool(p["sv_clock_only"])
    ma_clock = bool(p["ma_clock_only"])

    sdd = np.ones(K); cd = np.zeros(K, dtype=int); abv = np.zeros(K, dtype=int)
    sv = np.ones(K); vcd = np.zeros(K, dtype=int)
    ma_on = np.ones(K)
    prev_sdd = np.ones(K); prev_sv = np.ones(K); prev_ma_on = np.ones(K)
    w_prev = np.zeros(K)
    mv_hold = 1.0; mv_prev_exec = 1.0
    mp = 1.0; pcl = 0
    nav_v = 1.0; peak_v = 1.0
    hist = np.zeros(n)

    rets = np.zeros(n); turns = np.zeros(n); expos = np.zeros(n)
    W_out = np.zeros((n, K))
    mvs = np.zeros(n); mps = np.zeros(n)
    G_sdd = np.zeros((n, K)); G_sv = np.zeros((n, K)); G_ma = np.zeros((n, K))
    rebal_days = np.zeros(n, dtype=bool)
    gate_chg_days = np.zeros(n, dtype=bool)

    for t in range(n):
        wb = np.empty(K)
        for a in range(K):
            base_a = (1.0 - blend) * WB_ERC[t, a] + blend * wb_vec[a]
            wb[a] = base_a * L * (sdd[a] * sv[a] * ma_on[a])

        sig2 = 0.0
        if t > 0:
            sub_c = COV[t - 1]
            sig2 = float(wb @ sub_c @ wb)
        sig_p = np.sqrt(sig2) if sig2 > 0.0 else 0.035
        mv = 1.0
        if vol_cap > 0 and sig_p > 1e-6:
            mv = min(1.0, vol_cap / sig_p)
        if mv_band <= 0.0:
            mv_hold = mv
        else:
            is_clk = ((t + 1) % rebal == 0) or (t % rebal == 0)
            if is_clk or abs(mv - mv_hold) > mv_band * max(mv_hold, 1e-6):
                mv_hold = mv
        mv = mv_hold

        for a in range(K):
            wb[a] *= mv
            if w_cap[a] > 0 and wb[a] > w_cap[a]:
                wb[a] = w_cap[a]
            if a > 0:
                wb[a] *= mp

        ex_pre = float(wb.sum())
        if gross_cap > 0 and ex_pre > gross_cap:
            wb *= gross_cap / ex_pre

        wd_tmp = np.zeros(K)
        turn = 0.0
        any_gate_chg = False
        if t > 0:
            g = 1.0 + float(R[t - 1] @ w_prev)
            for a in range(K):
                wd_tmp[a] = w_prev[a] * (1.0 + R[t - 1, a])
                if g > 0.5:
                    wd_tmp[a] /= g
                if sdd[a] != prev_sdd[a] or sv[a] != prev_sv[a] or ma_on[a] != prev_ma_on[a]:
                    any_gate_chg = True

            if not drift_hold:
                turn = 0.5 * float(np.abs(wb - wd_tmp).sum())
            else:
                is_clk_day = (t % rebal == 0)
                mv_jump = abs(mv - mv_prev_exec) > 0.20 * max(mv_prev_exec, 1e-6)
                for a in range(K):
                    tmask = (is_clk_day or sdd[a] != prev_sdd[a] or sv[a] != prev_sv[a]
                             or ma_on[a] != prev_ma_on[a] or (mv_jump and mv_band >= 0.0))
                    if tmask:
                        turn += abs(wb[a] - wd_tmp[a])
                    else:
                        wb[a] = wd_tmp[a]
                turn *= 0.5
        else:
            turn = 0.5 * float(np.abs(wb).sum())

        prev_sdd[:] = sdd; prev_sv[:] = sv; prev_ma_on[:] = ma_on
        mv_prev_exec = mv
        rebal_days[t] = (t % rebal == 0)
        gate_chg_days[t] = any_gate_chg

        ex = float(wb.sum())
        carry = (1.0 - ex) * (cash_rate / 252.0 if ex <= 1.0 else fin_rate / 252.0)
        rp = float(R[t] @ wb) + carry - turn * 2.0 * fee_rate
        rets[t] = rp; turns[t] = turn; expos[t] = ex; W_out[t] = wb
        mvs[t] = mv; mps[t] = mp
        G_sdd[t] = sdd; G_sv[t] = sv; G_ma[t] = ma_on
        w_prev = wb

        nav_v *= (1.0 + rp)
        if nav_v > peak_v:
            peak_v = nav_v
        hist[t] = nav_v

        for a in range(K):
            if not valid[t, a]:
                sdd[a] = 0.0; sv[a] = 0.0
                if ma_in[a] > 0:
                    ma_on[a] = 0.0
                continue

            if ma_in[a] > 0 and (not ma_clock or (t + 1) % rebal == 0):
                if ma_on[a] > 0.5:
                    if PNAV[t, a] < MA[ma_out[a]][t, a]:
                        ma_on[a] = 0.0
                else:
                    if PNAV[t, a] > MA[ma_in[a]][t, a]:
                        ma_on[a] = 1.0

            hm = HMAX[pk[a]][t, a]
            dd_a = PNAV[t, a] / hm - 1.0 if hm > 0 else 0.0
            rm = rma[a]
            if sdd[a] > 0.5:
                if dd_a <= -th[a]:
                    sdd[a] = 0.0; cd[a] = cool_a[a]; abv[a] = 0
            else:
                cd[a] -= 1
                cond_ma = (rm <= 0 or PNAV[t, a] > MA[rm][t, a])
                abv[a] = abv[a] + 1 if cond_ma else 0
                clk_ok = ((t + 1) % rebal == 0) if reentry_clock else True
                if cd[a] <= 0 and abv[a] >= confirm_a[a] and clk_ok:
                    sdd[a] = 1.0; abv[a] = 0

            vth = vk_a[a]
            rv = REL_VOL[t, a]
            if vth > 0:
                if sv[a] > 0.5:
                    if rv >= vth and VOLBASE[t, a] > 1e-6:
                        sv[a] = 0.0; vcd[a] = vcool
                else:
                    vcd[a] -= 1
                    clk_sv = ((t + 1) % rebal == 0) if sv_clock else True
                    if vcd[a] <= 0 and rv <= vth * vhyst and clk_sv:
                        sv[a] = 1.0

        if pdd > 0:
            ddp = nav_v / peak_v - 1.0
            ssum = 0.0; cnt = 0
            for u in range(max(0, t - pma_win + 1), t + 1):
                ssum += hist[u]; cnt += 1
            mav = ssum / cnt
            if mp > 0.5:
                if ddp <= -pdd:
                    mp = pscale; pcl = pcool
            else:
                pcl -= 1
                if pcl <= 0 and (ddp >= -pdd * 0.45 or nav_v > mav):
                    mp = 1.0

    cn = np.cumprod(1.0 + rets)
    cn0 = np.concatenate([[1.0], cn])
    dd = cn0 / np.maximum.accumulate(cn0) - 1.0
    return dict(ret=rets, nav=cn, dd=dd[1:], W=W_out, turn=turns, expo=expos,
                mv=mvs, mp=mps, G_sdd=G_sdd, G_sv=G_sv, G_ma=G_ma,
                rebal_days=rebal_days, gate_chg_days=gate_chg_days)


def prefix_check(data: Dataset, ctx: dict, p: dict,
                 cut_dates=("2022-12-31", "2025-12-31"),
                 fin_rate: float = 0.05, cash_rate: float = 0.02,
                 fee_rate: float = 0.0002) -> dict[str, float]:
    full = simulate_v4(data, ctx, p, fin_rate=fin_rate, cash_rate=cash_rate,
                       fee_rate=fee_rate)["ret"]
    out: dict[str, float] = {}
    for cd_str in cut_dates:
        pos = np.where(data.idx <= pd.Timestamp(cd_str))[0]
        if len(pos) == 0:
            continue
        nc = int(pos[-1] + 1)
        sub = simulate_v4(data, ctx, p, fin_rate=fin_rate, cash_rate=cash_rate,
                          fee_rate=fee_rate, upto_n=nc)["ret"]
        out[str(cd_str)] = float(np.max(np.abs(sub - full[:nc])))
    return out
