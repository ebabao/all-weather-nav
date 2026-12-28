"""绩效统计、分年/月度收益、回撤爬坑与基准对账。"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _rnd(x, nd: int = 4):
    v = float(x)
    if not np.isfinite(v):
        return None
    return round(v, nd)


def nan_cumprod(r: np.ndarray) -> np.ndarray:
    """含 NaN 的基准收益序列：NaN 日记 0 收益（仅用于展示曲线，不编造基准涨跌幅）。"""
    return np.cumprod(1.0 + np.nan_to_num(r, nan=0.0))


def stats_from_returns(r: np.ndarray, bench: np.ndarray | None = None,
                       dates: pd.DatetimeIndex | None = None) -> dict:
    r = np.asarray(r, dtype=float)
    n = len(r)
    cn = np.cumprod(1.0 + r)
    cn0 = np.concatenate([[1.0], cn])
    dd = cn0 / np.maximum.accumulate(cn0) - 1.0
    years = max(1e-6, (dates[-1] - dates[0]).days / 365.25) if dates is not None and len(dates) > 1 else max(1e-6, n / 252.0)
    ann = cn[-1] ** (1.0 / years) - 1.0
    vol = float(np.std(r, ddof=1) * np.sqrt(252.0)) if n > 2 else 0.0
    mdd = float(dd.min())
    out = dict(
        total_return=_rnd((cn[-1] - 1.0) * 100, 2),
        cagr=_rnd(ann * 100, 2),
        vol_ann=_rnd(vol * 100, 2),
        max_drawdown=_rnd(-mdd * 100, 2),
        calmar=_rnd(ann / abs(mdd), 2) if mdd < -1e-9 else None,
        sharp=_rnd((ann - 0.02) / vol, 2) if vol > 1e-9 else None,
        final_nav=_rnd(cn[-1], 4),
        mae=None, curve_corr=None,
    )
    if bench is not None:
        b = np.nan_to_num(np.asarray(bench, dtype=float), nan=0.0)
        bc = np.cumprod(1.0 + b)
        out["mae"] = _rnd(np.mean(np.abs(r - b)) * 100, 2)
        out["curve_corr"] = _rnd(np.corrcoef(cn, bc)[0, 1], 4) if n > 3 and np.std(bc) > 1e-12 else None
    if dates is not None:
        out["dd_start"] = str(dates[int(np.argmin(dd[1:]))].date())
        # 最深回撤后的修复等待交易日数
        trough = int(np.argmin(dd[1:]))
        peak_level = float(np.maximum.accumulate(cn0[:trough + 1])[-1])
        rec = None
        for u in range(trough + 1, n):
            if cn[u] >= peak_level:
                rec = u - trough
                break
        out["recovery_days"] = rec
        out["underwater_days"] = int((dd[1:] < -1e-9).sum())
    return out


def segment_metrics(r: np.ndarray, oret: np.ndarray, idx: pd.DatetimeIndex,
                    start: str, end: str) -> dict:
    """与 ci011001_engine_v3.segment_metrics 同口径，用于回归黄金快照。"""
    pos = np.where((idx >= pd.Timestamp(start)) & (idx <= pd.Timestamp(end)))[0]
    if len(pos) == 0:
        raise ValueError(f"空区间: {start} ~ {end}")
    i0, i1 = int(pos[0]), int(pos[-1])
    base_i = i0 - 1 if i0 > 0 else 0
    ii = idx[pos]
    rr = np.asarray(r[pos], dtype=float)
    oo = np.asarray(oret[pos], dtype=float)
    cn = np.cumprod(1.0 + rr)
    co = np.cumprod(1.0 + np.nan_to_num(oo, nan=0.0))
    cn0 = np.concatenate([[1.0], cn])
    co0 = np.concatenate([[1.0], co])
    years = max(1e-6, (idx[i1] - idx[base_i]).days / 365.25)
    ann = float(cn[-1] ** (1.0 / years) - 1.0)
    vol = float(np.std(rr, ddof=1) * np.sqrt(252.0))
    dd = float((cn0 / np.maximum.accumulate(cn0) - 1.0).min())
    maes, yrows = [], []
    for y in sorted(set(ii.year)):
        m = ii.year == y
        p0 = int(np.where(m)[0][0])
        b = cn0[p0]; ob = co0[p0]
        seg = cn[m] / b; oseg = co[m] / ob
        ry, oy = float(seg[-1] - 1.0), float(oseg[-1] - 1.0)
        ydd = float((seg / np.maximum.accumulate(seg) - 1.0).min())
        maes.append(abs(ry - oy))
        yrows.append(dict(year=int(y), ret=round(ry * 100, 2), oret=round(oy * 100, 2),
                          dd=round(ydd * 100, 2)))
    le3 = sum(1 for x in yrows if x["dd"] >= -3.0)
    return dict(
        cum=round(float((cn[-1] - 1.0) * 100), 2), ann=round(ann * 100, 2),
        vol=round(vol * 100, 2), dd=round(dd * 100, 2),
        calmar=round(ann / abs(dd), 2) if dd < -1e-9 else 0.0,
        mae=round(float(np.mean(maes)) * 100, 2),
        le3=f"{le3}/{len(yrows)}",
    )


def yearly_table(idx: pd.DatetimeIndex, r: np.ndarray, oret: np.ndarray) -> list[dict]:
    cn = np.cumprod(1.0 + r)
    co = np.cumprod(1.0 + np.nan_to_num(oret, nan=0.0))
    cn0 = np.concatenate([[1.0], cn]); co0 = np.concatenate([[1.0], co])
    rows = []
    for y in sorted(set(idx.year)):
        m = (idx.year == y)
        pos = np.where(m)[0]
        p0 = int(pos[0])
        seg = cn[m] / cn0[p0]; oseg = co[m] / co0[p0]
        rr = r[m]; oo = np.nan_to_num(oret[m], nan=0.0)
        ry = float(seg[-1] - 1.0)
        ydd = float((seg / np.maximum.accumulate(seg) - 1.0).min())
        vol = float(np.std(rr, ddof=1) * np.sqrt(252.0)) if len(rr) > 2 else 0.0
        years = max(1e-6, len(rr) / 252.0)
        ann = seg[-1] ** (1.0 / years) - 1.0
        rows.append(dict(
            year=int(y), total_return_pct=round(ry * 100, 2),
            official_return_pct=round(float(oseg[-1] - 1.0) * 100, 2),
            max_drawdown_pct=round(-ydd * 100, 2),
            return_dd_ratio=round(ry / abs(ydd), 2) if ydd < -1e-9 else None,
            std_pct=round(vol * 100, 2),
            sharpe=round((ann - 0.02) / vol, 2) if vol > 1e-9 else None,
        ))
    return rows


def monthly_table(idx: pd.DatetimeIndex, r: np.ndarray) -> list[dict]:
    s = pd.Series(r, index=idx)
    g = s.groupby([idx.year, idx.month]).apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    return [dict(month=f"{y}-{m:02d}", ret_pct=round(v * 100, 2)) for (y, m), v in g.items()]
