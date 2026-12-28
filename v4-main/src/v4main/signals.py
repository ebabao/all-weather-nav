"""调仓事件提取、最新持仓与触发原因解释（全部来自引擎同源状态）。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ASSETS, ASSET_META, CASH_META, K
from .data import Dataset


def _drift_weights(W: np.ndarray, R: np.ndarray, t: int) -> np.ndarray:
    if t <= 0:
        return np.zeros(K)
    wd = W[t - 1] * (1.0 + R[t - 1])
    g = 1.0 + float(R[t - 1] @ W[t - 1])
    if g > 0.5:
        wd = wd / g
    return wd


def _gate_reason(a: int, prev_sdd, cur_sdd, prev_sv, cur_sv, prev_ma, cur_ma, p: dict) -> list[str]:
    out = []
    name = ASSET_META[ASSETS[a]]["name"]
    if cur_sdd[a] < prev_sdd[a] and prev_sdd[a] > 0.5:
        out.append(f"{name}距{p['pk'][a]}日高点回撤≥{p['th'][a]*100:g}% → 跌幅砍0")
    elif cur_sdd[a] > prev_sdd[a] and prev_sdd[a] < 0.5:
        out.append(f"{name}冷却结束且站上MA{p['rma'][a]}连续{p['confirm']}日 → 跌幅恢复")
    if cur_sv[a] < prev_sv[a] and prev_sv[a] > 0.5:
        out.append(f"{name}相对波动≥{p['vk'][a]:g}倍基线 → 波动砍0")
    elif cur_sv[a] > prev_sv[a] and prev_sv[a] < 0.5:
        out.append(f"{name}波动回落至{p['vk'][a]*p['vhyst']:.2f}倍内 → 波动恢复")
    if cur_ma[a] < prev_ma[a] and prev_ma[a] > 0.5:
        out.append(f"{name}跌破MA{p['ma_out'][a]} → 趋势关")
    elif cur_ma[a] > prev_ma[a] and prev_ma[a] < 0.5:
        out.append(f"{name}站上MA{p['ma_in'][a]} → 趋势开")
    return out


def build_signals(data: Dataset, sim: dict, p: dict, eval_start: str = "2009-12-24",
                  min_turn: float = 0.002) -> dict:
    idx, R, W = data.idx, data.R, sim["W"]
    expos = sim["expo"]
    nav = sim["nav"]
    G_sdd, G_sv, G_ma = sim["G_sdd"], sim["G_sv"], sim["G_ma"]
    mp = sim["mp"]
    mv = sim["mv"]
    start_i = int(np.where(idx >= pd.Timestamp(eval_start))[0][0])
    nav = nav / nav[start_i]  # 评估期起点归一化

    rebalances = []
    for t in range(max(1, start_i), data.N):
        wd = _drift_weights(W, R, t)
        traded = W[t] - wd
        t_turn = float(0.5 * np.abs(traded).sum())
        if t_turn < min_turn:
            continue
        reasons = []
        if t > 1:
            reasons += _gate_reason(
                0, G_sdd[t - 1], G_sdd[t], G_sv[t - 1], G_sv[t], G_ma[t - 1], G_ma[t], p)
            for a in range(1, K):
                reasons += _gate_reason(
                    a, G_sdd[t - 1], G_sdd[t], G_sv[t - 1], G_sv[t], G_ma[t - 1], G_ma[t], p)
        if abs(mp[t] - mp[t - 1]) > 1e-6:
            reasons.append("组合回撤达2.5% → 风险仓降险" if mp[t] < mp[t - 1] else "组合回撤收敛/站上MA20 → 风险仓恢复")
        if abs(mv[t] - mv[t - 1]) > 0.02:
            reasons.append(f"组合波动封顶系数 {mv[t - 1]:.2f}→{mv[t]:.2f}")
        if sim["rebal_days"][t] and not reasons:
            reasons.append("20日定期再平衡时钟")
        if not reasons:
            reasons.append("门控/漂移权重对齐")
        holdings = [ASSETS[a] for a in range(K) if W[t, a] > 1e-4]
        rebalances.append(dict(
            date=str(idx[t].date()),
            nav=round(float(nav[t]), 6),
            exposure=round(float(expos[t]), 4),
            turnover=round(t_turn, 4),
            fee=round(t_turn * 2 * p.get("_fee_rate", 0.0002), 6),
            mp=round(float(mp[t]), 4),
            mv=round(float(mv[t]), 4),
            holdings=holdings,
            weights={ASSETS[a]: round(float(W[t, a]), 6) for a in range(K)},
            cash=round(float(1.0 - expos[t]), 6),
            kind="建仓" if t == start_i else ("清仓/避险" if expos[t] < 0.05 else
                                          ("减仓" if t > 0 and expos[t] < expos[t - 1] - 0.02 else
                                           ("加仓" if t > 0 and expos[t] > expos[t - 1] + 0.02 else "换仓/调整"))),
            reason="；".join(dict.fromkeys(reasons))[:300],
        ))

    last = data.N - 1
    holdings = []
    for a in range(K):
        w = float(W[last, a])
        if w > 1e-4:
            holdings.append(dict(
                code=ASSET_META[ASSETS[a]]["code"],
                name=ASSET_META[ASSETS[a]]["name"],
                asset=ASSETS[a],
                role=ASSET_META[ASSETS[a]]["role"],
                weight=round(w * 100, 2),
                sdd=bool(G_sdd[last, a] > 0.5),
                sv=bool(G_sv[last, a] > 0.5),
                ma_on=bool(G_ma[last, a] > 0.5),
            ))
    cash = max(0.0, 1.0 - float(expos[last]))
    if cash > 1e-4:
        holdings.append(dict(code=CASH_META["code"], name=CASH_META["name"], asset="cash",
                             role=CASH_META["role"], weight=round(cash * 100, 2),
                             sdd=True, sv=True, ma_on=True))

    # 收盘时刻的门控状态变化（将在下一交易日生效）
    pending = []
    if last > 0:
        for a in range(K):
            pending += _gate_reason(
                a, G_sdd[last - 1], G_sdd[last], G_sv[last - 1], G_sv[last],
                G_ma[last - 1], G_ma[last], p)

    rebal_clock = int(p["rebal_clock"])
    next_clock_steps = rebal_clock - ((last + 1) % rebal_clock)
    next_clock = str(idx[min(last + next_clock_steps, data.N - 1)].date())
    return dict(
        as_of=str(idx[last].date()),
        decision_date=str(idx[last].date()),
        next_rebalance=next_clock,
        current_exposure=round(float(expos[last]) * 100, 2),
        current_cash=round(cash * 100, 2),
        will_change=bool(pending),
        changed=pending,
        circuit=bool(mp[last] < 0.5),
        holdings=holdings,
        rebalances=rebalances,
    )
