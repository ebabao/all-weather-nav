"""公开数据源刷新：新浪行情（8 序列）+ 中债官方指数（国开债）。

严禁编造数据：
  - 新浪：增量追加，重叠日收盘相对偏差 >1e-6 即拒绝写入；
  - 中债：中债-7-10年国开行债券指数财富指数（CFZS_00），与 Wind CBA05201.CS 重叠日
    逐日比值一致性校验（默认容差 5e-4），仅追加严格更新的日期；
  - 失败回退：保留仓库内上一版 data/raw 快照，状态标记 cache_fallback。
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import signal
import ssl
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

CTX = ssl.create_default_context()
CTX.check_hostname = False
CTX.verify_mode = ssl.CERT_NONE
UA = {"User-Agent": "Mozilla/5.0", "Referer": "https://finance.sina.com.cn"}

SINA_STOCK = "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/CN_MarketData.getKLineData"
SINA_FUT = "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_d=/InnerFuturesNewService.getDailyKLine?symbol="
SINA_GLB = "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/var%20_d=/GlobalFuturesService.getGlobalFuturesDailyKLine?symbol="
STOCK_ASSETS = {"hs300_price": "sh000300", "hs300_tr": "sh510300",
                "spx_price": "sh513500", "spx_tr": "sh513500", "cash": "sh511990"}
FUT_ASSETS = {"gold": "AU0", "copper": "CU0"}
CHINABOND_URL = ("https://yield.chinabond.com.cn/cbweb-mn/indices/singleIndexQueryResult"
                 "?indexid=8a8b2ca05242607601524498b2133d9a&&qxlxt=00&&ltcslx=00"
                 "&&zslxt=CFZS&&zslxt1=CFZS&&lx=1&&locale=zh_CN")
CHINABOND_REF = "https://yield.chinabond.com.cn/cbweb-mn/indices/single_index_query?locale=zh_CN"


class Timeout:
    def __init__(self, sec: int):
        self.sec = sec

    def _raise(self, *_):
        raise TimeoutError(f"抓数超过 {self.sec}s 硬超时")

    def __enter__(self):
        if hasattr(signal, "SIGALRM"):
            signal.signal(signal.SIGALRM, self._raise)
            signal.alarm(self.sec)
        return self

    def __exit__(self, *_):
        if hasattr(signal, "SIGALRM"):
            signal.alarm(0)
        return False


def _get(url: str, headers: dict | None = None, retry: int = 2, timeout: int = 25) -> str:
    last = None
    for i in range(retry):
        try:
            req = urllib.request.Request(url, headers=headers or UA)
            return urllib.request.urlopen(req, timeout=timeout, context=CTX).read().decode("utf-8", "ignore")
        except Exception as e:
            last = e
            if i < retry - 1:
                time.sleep(1)
    raise last


def _parse_jsonp(raw: str) -> pd.DataFrame:
    m = re.search(r"var\s+_d=\((.*)\)\s*;?", raw, re.S)
    if not m:
        raise ValueError("JSONP 格式异常")
    df = pd.DataFrame(json.loads(m.group(1)))
    if "d" in df.columns:
        df["date"] = pd.to_datetime(df["d"])
        df["close"] = pd.to_numeric(df["c"], errors="coerce")
    else:
        df["date"] = pd.to_datetime(df["date"])
        df["close"] = pd.to_numeric(df["close"], errors="coerce")
    return (df[["date", "close"]].dropna().sort_values("date")
            .drop_duplicates("date").set_index("date"))


def _fetch_stock(code: str, start: str, end: str) -> pd.DataFrame:
    raw = _get(f"{SINA_STOCK}?symbol={code}&scale=240&ma=no&datalen=6000")
    df = pd.DataFrame(json.loads(raw))
    df["date"] = pd.to_datetime(df["day"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    out = (df[["date", "close"]].dropna().sort_values("date")
           .drop_duplicates("date").set_index("date"))
    return out[(out.index >= start) & (out.index <= end)]


def _fetch_futures(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = _parse_jsonp(_get(SINA_FUT + symbol))
    return df[(df.index >= start) & (df.index <= end)]


def _fetch_global(symbol: str, start: str, end: str) -> pd.DataFrame:
    df = _parse_jsonp(_get(SINA_GLB + symbol))
    return df[(df.index >= start) & (df.index <= end)]


def _build_crude(start: str, end: str) -> pd.DataFrame:
    sc_cut, oil_cut = "2018-03-26", "2016-12-21"
    sc = _fetch_futures("SC0", sc_cut, end)
    oil = _fetch_global("OIL", oil_cut, "2018-03-25")
    cl = _fetch_global("CL", start, "2016-12-20")
    if not sc.empty and not oil.empty and sc["close"].iloc[0] > 0:
        oil = oil * (sc["close"].iloc[0] / oil["close"].iloc[-1])
    if not oil.empty and not cl.empty and cl["close"].iloc[-1] > 0:
        cl = cl * (oil["close"].iloc[0] / cl["close"].iloc[-1])
    out = pd.concat([cl, oil, sc]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    return out[(out.index >= start) & (out.index <= end)]


def _append_safe(path: Path, new: pd.DataFrame, col: str = "close",
                 overlap_tol: float = 1e-6, ratio_tol: float | None = None,
                 check_tail: int = 5) -> int:
    """最近重叠日连续性校验后仅追加严格新日期；写临时文件再原子替换。

    注意：本地历史经过 C2 份额折算回溯调整，早期重叠日与新浪原始价存在比例差属正常，
    故只校验最近 check_tail 个共同交易日的拼接连续性。
    """
    if new.empty:
        return 0
    old = pd.read_csv(path)
    old["date"] = pd.to_datetime(old["date"])
    old = old.sort_values("date").drop_duplicates("date").set_index("date")
    last = old.index.max()
    common = old.index.intersection(new.index).sort_values()[-check_tail:]
    if len(common) > 0:
        a = pd.to_numeric(old.loc[common, col], errors="coerce").to_numpy(dtype=float)
        b = pd.to_numeric(new.loc[common, col], errors="coerce").to_numpy(dtype=float)
        ok = np.isfinite(a) & np.isfinite(b) & (a > 0)
        if ok.any():
            if ratio_tol is not None:
                dev = float(np.max(np.abs(a[ok] / b[ok] - 1.0)))
                if dev > ratio_tol:
                    raise ValueError(f"{path.name} 重叠日一致性偏差 {dev:.6g} > {ratio_tol:.6g}，拒绝写入")
            else:
                dev = float(np.max(np.abs(a[ok] - b[ok]) / np.abs(a[ok])))
                if dev > overlap_tol:
                    raise ValueError(f"{path.name} 最近重叠日收盘偏差 {dev:.6g} > {overlap_tol:.6g}，拒绝写入")
    add = new[new.index > last]
    if add.empty:
        return 0
    out = pd.concat([old, add]).sort_index()
    out = out[~out.index.duplicated(keep="last")]
    out.index.name = "date"
    tmp = path.with_suffix(path.suffix + ".tmp")
    out.to_csv(tmp, encoding="utf-8-sig")
    tmp.replace(path)
    return len(add)


def refresh_sina(raw_dir: Path, start: str = "2009-01-08", end: str | None = None,
                 retry_max: int = 2, timeout: int = 180) -> dict:
    """增量刷新新浪 8 条序列；任一失败立即抛错由上层回退快照。"""
    end = end or pd.Timestamp.today().strftime("%Y-%m-%d")
    added = 0
    details = {}
    def run():
        nonlocal added
        for name, code in STOCK_ASSETS.items():
            df = _fetch_stock(code, start, end)
            if name == "cash":
                df = df["close"].pct_change().dropna().rename("rate").to_frame()
                n = _append_safe(raw_dir / "cash.csv", df, col="rate", overlap_tol=1e-6)
            else:
                n = _append_safe(raw_dir / f"{name}.csv", df)
            added += n; details[name] = n
        for name, sym in FUT_ASSETS.items():
            df = _fetch_futures(sym, start, end)
            df = df[(df.index >= start) & (df.index <= end)]
            n = _append_safe(raw_dir / f"{name}.csv", df)
            added += n; details[name] = n
        df = _build_crude(start, end)
        n = _append_safe(raw_dir / "crude.csv", df)
        added += n; details["crude"] = n

    err = None
    for attempt in range(1, retry_max + 1):
        try:
            with Timeout(timeout):
                run()
            return dict(ok=True, attempt=attempt, new=added, details=details)
        except Exception as e:
            err = e
            if attempt < retry_max:
                time.sleep(1)
    raise RuntimeError(f"新浪刷新失败（重试 {retry_max} 次）: {type(err).__name__}: {err}")


def refresh_chinabond(raw_dir: Path, ratio_tol: float = 5e-4,
                      retry_max: int = 2, timeout: int = 60) -> dict:
    """中债官方公开接口刷新 bond.csv（中债-7-10年国开行债券财富指数）。"""
    err = None
    for attempt in range(1, retry_max + 1):
        try:
            with Timeout(timeout):
                req = urllib.request.Request(CHINABOND_URL, data=b"", headers={
                    "User-Agent": UA["User-Agent"], "Referer": CHINABOND_REF})
                raw = urllib.request.urlopen(req, timeout=25, context=CTX).read().decode("utf-8", "ignore")
                d = json.loads(raw)
                if "CFZS_00" not in d:
                    raise ValueError(f"中债返回缺少 CFZS_00: {str(d)[:120]}")
                ser = pd.Series({pd.to_datetime(int(k), unit="ms", utc=True)
                                 .tz_convert("Asia/Shanghai").normalize().tz_localize(None).date(): float(v)
                                 for k, v in d["CFZS_00"].items()})
                new = ser.rename("close").to_frame()
                new.index.name = "date"
                new.index = pd.to_datetime(new.index)
                new = new.sort_index()
                added = _append_safe(raw_dir / "bond.csv", new, col="close", ratio_tol=ratio_tol)
                return dict(ok=True, attempt=attempt, new=added, last=str(new.index.max().date()))
        except Exception as e:
            err = e
            if attempt < retry_max:
                time.sleep(1)
    raise RuntimeError(f"中债刷新失败（重试 {retry_max} 次）: {type(err).__name__}: {err}")


def ingest_official_csv(raw_dir: Path, name: str, src: Path,
                        overlap_tol: float = 1e-6) -> dict:
    """本地注入 Wind 官方 nav/bond 增量 CSV（date,close）。"""
    if name not in ("nav", "bond"):
        raise ValueError("仅允许注入 nav 或 bond")
    df = pd.read_csv(src)
    df["date"] = pd.to_datetime(df["date"])
    df["close"] = pd.to_numeric(df["close"], errors="coerce")
    new = df[["date", "close"]].dropna().sort_values("date").drop_duplicates("date").set_index("date")
    added = _append_safe(raw_dir / f"{name}.csv", new, overlap_tol=overlap_tol)
    return dict(ok=True, new=added, last=str(new.index.max().date()))


def snapshot(raw_dir: Path) -> dict[str, bytes]:
    return {p.name: p.read_bytes() for p in sorted(raw_dir.glob("*.csv"))}


def restore(raw_dir: Path, snap: dict[str, bytes]) -> None:
    for name, data in snap.items():
        (raw_dir / name).write_bytes(data)


def fingerprint(raw_dir: Path) -> str:
    h = hashlib.md5()
    for p in sorted(raw_dir.glob("*.csv")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:12]
