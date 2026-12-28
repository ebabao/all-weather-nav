"""数据加载、幂等清洗、因果特征构建与完整性硬门禁。

口径与 v3/v4 研究脚本完全一致：
  - 交易日历 = 原指数 nav.csv 与国开债 bond.csv 日期并集（Wind/中债官方日历）；
  - oret 为原指数日收益，若官方综合指数 nav 更新滞后则对应日标记 NaN（绝不补造）；
  - 六资产 R 对齐到该日历，非报价日收益记 0 且 raw_valid=False；
  - 仅桥接两侧均有真实报价、连续 <=2 日的孤立缺口，>=3 日连续缺失绝不桥接；
  - 连续满 cov_win(60) 个有效交易日才进入 ERC 池；
  - 硬门禁：国开债在 nav.csv 官方交易日历上缺失交易日必须为 0，否则拒绝回测。
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ASSETS, K, RAW_DIR

PRICE_FILES = ["nav", "bond", "hs300_price", "hs300_tr", "spx_price", "spx_tr",
               "gold", "copper", "crude"]
RETURN_FILES = ["bond", "hs300_tr", "spx_tr", "gold", "copper", "crude"]
CASH_FILE = "cash"


def _load_close(raw_dir: Path, name: str) -> pd.Series:
    p = raw_dir / f"{name}.csv"
    if not p.exists():
        raise FileNotFoundError(f"缺少数据文件 {p}")
    df = pd.read_csv(p)
    df.columns = [c.strip().lower() for c in df.columns]
    if "date" not in df.columns or "close" not in df.columns:
        raise ValueError(f"{p} 必须包含 date, close 列")
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values("date").drop_duplicates("date").set_index("date")
    s = pd.to_numeric(df["close"], errors="coerce")
    if (s <= 0).any():
        raise ValueError(f"{p} 存在非正价格")
    return s.dropna()


def _clean_share_split(s: pd.Series, thresh: float = 0.35) -> tuple[pd.Series, int]:
    """C2 份额折算台阶跳变：幂等，仅在检测到新的台阶时回溯调整。"""
    r = s.pct_change()
    adjusted = s.copy()
    n = 0
    for d in r[r.abs() > thresh].index:
        i = s.index.get_loc(d)
        if i < 1 or i + 5 >= len(s):
            continue
        before, after = s.iloc[i - 1], s.iloc[i]
        future_mean = s.iloc[i + 1:i + 6].mean()
        if abs(future_mean / after - 1) < 0.10 and r[d] < -thresh:
            ratio = before / after
            adjusted.iloc[:i] = adjusted.iloc[:i] * (1.0 / ratio)
            n += 1
    return adjusted, n


def _winsorize_spike(s: pd.Series, thresh: float = 0.25) -> tuple[pd.Series, int]:
    """C4 孤立尖峰：次日反向回补 >50% 时用前后日几何均值替代。"""
    r = s.pct_change()
    adjusted = s.copy()
    n = 0
    for i in range(1, len(s) - 1):
        ri = r.iloc[i]
        if pd.isna(ri) or abs(ri) <= thresh:
            continue
        r_next = r.iloc[i + 1]
        if np.sign(r_next) != np.sign(ri) and abs(r_next) > abs(ri) * 0.5:
            adjusted.iloc[i] = np.sqrt(s.iloc[i - 1] * s.iloc[i + 1])
            n += 1
    return adjusted, n


@dataclass
class Dataset:
    idx: pd.DatetimeIndex
    nav: pd.Series
    oret: np.ndarray          # 原指数日收益（nav 滞后日为 NaN）
    oret_valid: np.ndarray    # bool，标记基准有效日
    R: np.ndarray             # (N, 6)
    raw_valid: np.ndarray     # (N, 6) bool
    valid: np.ndarray         # (N, 6) bool, 60 日预热后
    COV: np.ndarray           # (N, 6, 6)
    VOL20: np.ndarray
    VOLBASE: np.ndarray
    REL_VOL: np.ndarray
    PNAV: np.ndarray
    MA: dict[int, np.ndarray]
    HMAX: dict[int, np.ndarray]
    bridged_missing: dict[str, int] = field(default_factory=dict)
    clean_counts: dict[str, int] = field(default_factory=dict)
    data_md5: str = ""
    official_last: str = ""
    bond_last: str = ""
    sina_last: str = ""

    @property
    def N(self) -> int:
        return len(self.idx)


def build_dataset(raw_dir: Path | None = None, cov_win: int = 60,
                  eval_start: str = "2009-12-24", min_date: str = "2009-01-08") -> Dataset:
    raw_dir = Path(raw_dir) if raw_dir else RAW_DIR
    prices = {name: _load_close(raw_dir, name) for name in PRICE_FILES}

    clean_counts: dict[str, int] = {}
    for name in ("spx_price", "spx_tr", "hs300_tr", "hs300_price"):
        prices[name], n = _clean_share_split(prices[name])
        if n:
            clean_counts[f"split_{name}"] = n
    for name in ("gold", "copper", "crude"):
        prices[name], n = _winsorize_spike(prices[name])
        if n:
            clean_counts[f"spike_{name}"] = n

    # 原油接续点校验（不得出现虚假跳空）
    for d in ("2016-12-21", "2018-03-26"):
        t = pd.Timestamp(d)
        if t in prices["crude"].index:
            rv = prices["crude"].pct_change().get(t, 0.0)
            if abs(rv) > 0.05:
                raise ValueError(f"crude 接续点 {d} 收益异常 {rv:.4f}")

    nav = prices["nav"]
    bond = prices["bond"]
    # 硬门禁：国开债在原指数交易日历上不允许缺失（防止跨年断档拼接静默污染回测）
    bond_miss = int(len(nav.index.difference(bond.index)))
    if bond_miss > 0:
        recent = [str(d.date()) for d in nav.index.difference(bond.index) if d >= pd.Timestamp("2024-01-01")]
        raise RuntimeError(f"bond.csv 在原指数日历上缺失 {bond_miss} 个交易日，拒绝回测；近年缺失: {recent[:20]}")

    # 历史日历严格以官方 nav.index 为准；仅当 bond 官方发布晚于 nav 时，
    # 用 bond 的新增日期向后延伸日历（绝不插补历史日历，保证 20 日时钟与既有研究一致）。
    idx = nav.index.union(bond.index[bond.index > nav.index.max()])
    idx = idx[idx >= pd.Timestamp(min_date)]
    oret_full = nav.reindex(idx).pct_change()
    oret_valid = oret_full.notna().to_numpy(dtype=bool)
    oret = np.where(oret_valid, oret_full.to_numpy(dtype=float), np.nan)

    ret = pd.DataFrame({asset: prices[src].pct_change()
                        for asset, src in zip(ASSETS, RETURN_FILES)}).reindex(idx)
    R = np.column_stack([pd.to_numeric(ret[c], errors="coerce").fillna(0.0).values for c in ASSETS]).astype(float)
    nav_s = nav.reindex(idx).astype(float)

    raw_valid = np.zeros((len(idx), K), dtype=bool)
    for j, src in enumerate(RETURN_FILES):
        ds = set(prices[src].index)
        raw_valid[:, j] = [t in ds for t in idx]

    # 孤立缺口桥接（<=2 日且两侧有真实报价），>=3 日不桥接
    elig = raw_valid.copy()
    bridged: dict[str, int] = {}
    for j in range(K):
        n = len(idx)
        i = 0
        cnt = 0
        while i < n:
            if elig[i, j]:
                i += 1
                continue
            s0 = i
            while i < n and not elig[i, j]:
                i += 1
            run_len = i - s0
            if run_len <= 2 and s0 > 0 and i < n and raw_valid[s0 - 1, j] and raw_valid[i, j]:
                elig[s0:i, j] = True
                cnt += run_len
        bridged[ASSETS[j]] = cnt
    valid = np.zeros_like(raw_valid)
    for j in range(K):
        valid[:, j] = (pd.Series(elig[:, j]).rolling(cov_win, min_periods=cov_win).sum().values >= cov_win)

    N = len(idx)
    COV = np.zeros((N, K, K))
    for t in range(N):
        sub = R[max(0, t - cov_win + 1):t + 1]
        COV[t] = np.cov(sub.T) * 252 if len(sub) > 5 else np.eye(K) * 0.01

    VOL20 = np.zeros((N, K))
    for j in range(K):
        VOL20[:, j] = pd.Series(R[:, j]).rolling(20, min_periods=10).std().values * np.sqrt(252)
    VOLBASE = np.zeros((N, K))
    for j in range(K):
        VOLBASE[:, j] = pd.Series(VOL20[:, j]).rolling(250, min_periods=60).median().values
    REL_VOL = np.where(VOLBASE > 1e-6, VOL20 / np.maximum(VOLBASE, 1e-6), 1.0)
    for j in range(K):
        REL_VOL[~valid[:, j], j] = 0.0

    PNAV = np.cumprod(1.0 + R, axis=0)
    MA = {m: pd.DataFrame(PNAV).rolling(m, min_periods=1).mean().values for m in (15, 20, 30, 40, 60, 80)}
    HMAX = {w: pd.DataFrame(PNAV).rolling(w, min_periods=1).max().values for w in (20, 40, 60)}

    mat = np.column_stack([prices[n].reindex(idx).to_numpy(dtype=float) for n in PRICE_FILES])
    data_md5 = hashlib.md5(np.round(np.nan_to_num(mat), 8).tobytes()).hexdigest()[:12]

    sina_last = max(prices[n].index.max() for n in ("hs300_tr", "spx_tr", "gold", "copper", "crude"))
    return Dataset(
        idx=idx, nav=nav_s, oret=oret, oret_valid=oret_valid, R=R,
        raw_valid=raw_valid, valid=valid, COV=COV, VOL20=VOL20, VOLBASE=VOLBASE,
        REL_VOL=REL_VOL, PNAV=PNAV, MA=MA, HMAX=HMAX,
        bridged_missing=bridged, clean_counts=clean_counts, data_md5=data_md5,
        official_last=str(nav.index.max().date()), bond_last=str(bond.index.max().date()),
        sina_last=str(sina_last.date()),
    )
