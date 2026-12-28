#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""v4-MAIN 每日数据同步主程序。

执行链：
  Step 1 行情刷新：新浪 8 序列 + 中债官方国开债财富指数并存增量追加；
         任一失败 → 恢复仓库内上一版 data/raw 快照，标记 cache_fallback，绝不编造。
  Step 2 严格回放：build_dataset(硬门禁) → build_context(因果) → simulate_v4(T-1 信号)；
         prefix 截断重算差异必须为 0，否则拒绝发布。
  Step 3 同源接口：生成 meta/nav/signal/weights/rebalances/monthly/sync_audit 并校验契约。
  Step 4 幂等：数据指纹 + 参数指纹一致且非 --force 时跳过重写，仅追加 skipped 巡检。

用法：
  python scripts/sync_daily.py                 # 完整每日同步
  python scripts/sync_daily.py --no-refresh    # 跳过抓数，用仓库内快照回放
  python scripts/sync_daily.py --force         # 忽略幂等强制重写
  python scripts/sync_daily.py --dry-run       # 只计算与校验，不落盘
  python scripts/sync_daily.py --official-nav FILE   # 本地注入 Wind 官方 nav.csv
"""
from __future__ import annotations

import argparse
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd

from v4main.api import generate_api, jload, run_id, validate_api
from v4main.config import API_DIR, ASSETS, RAW_DIR, load_settings
from v4main.context import build_context
from v4main.data import build_dataset
from v4main.engine import prefix_check, simulate_v4
from v4main import providers

CN = timezone(timedelta(hours=8))


def main() -> int:
    ap = argparse.ArgumentParser(description="CI011001 v4-MAIN 数据同步")
    ap.add_argument("--no-refresh", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--official-nav", type=str, default=None, help="Wind 官方 nav 增量 CSV(date,close)")
    ap.add_argument("--official-bond", type=str, default=None, help="Wind 官方 bond 增量 CSV(date,close)")
    args = ap.parse_args()

    settings = load_settings()
    rid = run_id()
    now = datetime.now(CN).isoformat(timespec="seconds")
    warnings: list[str] = []
    snap = providers.snapshot(RAW_DIR) if not args.no_refresh and not args.dry_run else {}
    old_md = providers.fingerprint(RAW_DIR)
    old_meta = jload(API_DIR / "meta.json", {})

    retry = 0
    scraped = 0
    if args.no_refresh:
        status, source = "ok", "snapshot_replay"
    elif args.dry_run:
        status, source = "ok", "dry_run"
    elif args.official_nav:
        r1 = providers.ingest_official_csv(RAW_DIR, "nav", Path(args.official_nav))
        scraped = r1["new"]
        status, source = "ok", "wind_official_inject"
    elif args.official_bond:
        r1 = providers.ingest_official_csv(RAW_DIR, "bond", Path(args.official_bond))
        scraped = r1["new"]
        status, source = "ok", "wind_official_inject"
    else:
        try:
            r_sina = providers.refresh_sina(
                RAW_DIR, retry_max=int(settings.policy["refresh_retry_max"]),
                timeout=int(settings.policy["refresh_timeout_sec"]))
            retry = r_sina["attempt"] - 1
            scraped += r_sina["new"]
            try:
                r_cb = providers.refresh_chinabond(
                    RAW_DIR, ratio_tol=float(settings.policy["bond_consistency_max_ratio_dev"]))
                scraped += r_cb["new"]
                retry += r_cb["attempt"] - 1
                source = "fresh_sina_chinabond" if scraped > 0 else "fresh_no_new"
            except Exception as e:
                warnings.append(f"chinabond_refresh_failed: {str(e)[:160]}")
                source = "fresh_sina_bond_cached"
            status = "ok"
        except Exception as e:
            providers.restore(RAW_DIR, snap)
            status, source = "fallback", "cache_fallback"
            warnings.append(f"refresh_failed: {str(e)[:200]}")
            print(f"[WARN] 抓数失败，已回退快照: {warnings[-1]}")

    data = build_dataset(RAW_DIR, cov_win=settings.cov_win, eval_start=settings.eval_start)
    ctx = build_context(data)
    sim = simulate_v4(data, ctx, settings.params,
                      fin_rate=settings.fin_rate, cash_rate=settings.cash_rate,
                      fee_rate=settings.fee_rate)

    # 无未来函数硬门禁
    pc = prefix_check(data, ctx, settings.params,
                      fin_rate=settings.fin_rate, cash_rate=settings.cash_rate,
                      fee_rate=settings.fee_rate)
    for k, v in pc.items():
        assert v == 0.0, f"prefix 校验失败 {k}: {v:.3e}"

    md = providers.fingerprint(RAW_DIR)
    sync_info = dict(status=status, source=source, run_id=rid, last_sync=now,
                     scraped=scraped, new=max(0, scraped), retry=retry,
                     fallback=(status == "fallback"), warnings=warnings)

    if args.dry_run:
        print(f"[DRY-RUN] as_of={str(data.idx[-1].date())} md={md} prefix={pc} "
              f"source={source} warnings={warnings}")
        return 0

    if (not args.force and old_meta.get("data_md5") == md
            and old_meta.get("params_fp") == settings.params_fp
            and old_md == md and status == "ok"):
        audit = jload(API_DIR / "sync_audit.json", {"schema": "v4main/audit@1", "runs": []})
        audit["runs"] = ([dict(run_id=rid, time=now, status="skipped", source=source,
                               new=0, retry=retry, fallback=False, md=md,
                               as_of=old_meta.get("as_of"), warnings=["idempotent"])]
                         + audit["runs"])[:30]
        from v4main.api import jdump
        jdump(audit, API_DIR / "sync_audit.json")
        print(f"[SKIP] 数据与参数指纹一致，跳过重写：md={md} fp={settings.params_fp}")
        return 0

    out = generate_api(settings, data, sim, API_DIR, sync_info)
    check = validate_api(API_DIR)

    # 导出逐日研究 CSV（同源）
    start_i = int(np.where(data.idx >= pd.Timestamp(settings.eval_start))[0][0])
    df = pd.DataFrame(index=data.idx[start_i:])
    df["official_ret"] = data.oret[start_i:]
    df["official_nav"] = np.cumprod(1.0 + np.nan_to_num(data.oret[start_i:], nan=0.0))
    df["v4_main_ret"] = sim["ret"][start_i:]
    df["v4_main_nav"] = sim["nav"][start_i:]
    df["v4_main_dd"] = sim["dd"][start_i:]
    df["v4_main_expo"] = sim["expo"][start_i:]
    for j, a in enumerate(ASSETS):
        df[f"v4_main_w_{a}"] = sim["W"][start_i:, j]
    df["v4_main_w_cash"] = 1.0 - sim["expo"][start_i:]
    df.to_csv(API_DIR / "backtest_v4_main.csv", encoding="utf-8-sig")

    site_dir = ROOT / "site"
    if site_dir.exists():
        (site_dir / "data").mkdir(parents=True, exist_ok=True)
        for p in API_DIR.iterdir():
            if p.is_file() and not p.name.endswith(".tmp"):
                shutil.copy2(p, site_dir / "data" / p.name)
        for name in ("index.html", ".nojekyll"):
            src = ROOT / name
            if src.exists():
                shutil.copy2(src, site_dir / name)

    print(f"[OK] as_of={check['as_of']} bars={check['bars']} "
          f"rebalances={check['rebalances']} md={md} fp={settings.params_fp} "
          f"source={source} new={scraped} prefix={pc} warnings={warnings}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
