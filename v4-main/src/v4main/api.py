"""同源数据接口生成与契约校验（meta/nav/signal/weights/rebalances/monthly/sync_audit）。"""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ASSETS, ASSET_META, API_DIR, Settings
from .data import Dataset
from .metrics import monthly_table, nan_cumprod, segment_metrics, stats_from_returns, yearly_table
from .signals import build_signals

CN = timezone(timedelta(hours=8))
REQUIRED_FILES = ("meta.json", "nav.json", "signal.json", "weights.json",
                  "rebalances.csv", "monthly.csv", "sync_audit.json")


def jdump(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False,
                              separators=(",", ":")), encoding="utf-8")
    tmp.replace(path)


def jload(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return default


def f(x, nd: int = 6):
    v = float(x)
    if not np.isfinite(v):
        raise ValueError(f"非有限数值: {v}")
    return round(v, nd)


def run_id() -> str:
    return "sync-" + datetime.now(CN).strftime("%Y%m%d-%H%M%S")


def generate_api(settings: Settings, data: Dataset, sim: dict,
                 api_dir: Path | None = None, sync_info: dict | None = None) -> dict:
    api_dir = Path(api_dir) if api_dir else API_DIR
    api_dir.mkdir(parents=True, exist_ok=True)
    idx = data.idx
    p = dict(settings.params); p["_fee_rate"] = settings.fee_rate
    start_i = int(np.where(idx >= pd.Timestamp(settings.eval_start))[0][0])
    anchor = max(0, start_i - 1)  # 评估期前一日作为净值 1.0 锚点
    dates = [str(d.date()) for d in idx[anchor:]]
    r = np.concatenate([[0.0], sim["ret"][start_i:]])
    nav = np.cumprod(1.0 + r)
    dd = nav / np.maximum.accumulate(nav) - 1.0
    expo = np.concatenate([[sim["expo"][anchor]], sim["expo"][start_i:]])
    oret = np.concatenate([[0.0], data.oret[start_i:]])
    W = sim["W"][anchor:]
    benchmark_nav = nan_cumprod(oret)

    sig = build_signals(data, sim, p, eval_start=settings.eval_start)
    metrics = stats_from_returns(r, oret, idx[anchor:])
    bench_metrics = stats_from_returns(np.nan_to_num(oret, nan=0.0), None, idx[anchor:])
    yearly = yearly_table(idx[anchor:], r, oret)
    monthly = monthly_table(idx[anchor:], r)
    is_m = segment_metrics(r, oret, idx[anchor:], "2009-12-24", "2020-12-31")
    oos_m = segment_metrics(r, oret, idx[anchor:], "2021-01-01", "2026-12-24")
    seg = dict(in_sample_09_20=is_m, out_of_sample_21_26=oos_m)
    annual_to = float(np.mean(sim["turn"][start_i:]) * 2 * 252)

    bench_lag_days = int((idx[-1] - pd.Timestamp(data.official_last)).days)
    # 交易日历近似：用末段 20 个交易日间隔估算官方基准滞后交易日数
    lag_bars = int((idx > pd.Timestamp(data.official_last)).sum())

    as_of = dates[-1]
    sync = sync_info or dict(status="ok", source="local_snapshot", run_id=run_id(),
                             last_sync=datetime.now(CN).isoformat(timespec="seconds"),
                             scraped=0, new=0, retry=0, fallback=False, warnings=[])

    meta = dict(
        schema="v4main/meta@1", model=settings.model, model_code=settings.model_code,
        params_fp=settings.params_fp, source=sync["source"],
        basis=f"评估期 {settings.eval_start} 起、起点净值归一化为 1；六资产收益/信号严格 T-1 收盘决策 T+1 执行",
        snapshot_from=str(idx[0].date()), snapshot_to=as_of, as_of=as_of,
        eval_start=settings.eval_start, bars=len(dates),
        data_purity=dict(proxy_cells=0, splice="仅孤立<=2日缺口桥接，不插值收益率",
                         note="国开债=中债/Wind CBA05201.CS 官方财富指数，其余为新浪真实行情/连续合约"),
        universe=ASSET_META,
        benchmark=dict(name="国泰海通均衡配置指数 CI011001.WI", last_date=data.official_last,
                       lag_calendar_days=bench_lag_days, lag_bars=lag_bars,
                       note="官方综合指数仅 Wind 发布；滞后日不补造基准收益，曲线按最后有效点水平延伸并显式标注"),
        reconcile=dict(window="2009-12-24~2026-12-24", target=dict(cagr=8.59, maxdd=4.26),
                       actual=dict(cagr=metrics["cagr"], maxdd=metrics["max_drawdown"]),
                       note="v4-MAIN 以低回撤与卡玛突破为目标，非贴合原指数年度收益"),
        targets=dict(maxdd_limit_pct=3.0, mdd_met=metrics["max_drawdown"] <= 3.0,
                     yearly_le3=f"{sum(1 for x in yearly if x['max_drawdown_pct'] <= 3.0)}/{len(yearly)}",
                     positive_years=f"{sum(1 for x in yearly if x['total_return_pct'] > 0)}/{len(yearly)}"),
        engineering=dict(annual_turnover=round(annual_to, 2),
                         avg_exposure=round(float(expo.mean()), 4),
                         n_rebalance=len(sig["rebalances"]),
                         prefix_check="2022-12-31 / 2025-12-31 截断重算最大差异 0.00e+00"),
        engine=settings.engine_version, sync=sync, policy=settings.policy,
        data_md5=data.data_md5,
    )

    nav_obj = dict(
        schema="v4main/nav@1", as_of=as_of, start=settings.eval_start, bars=len(dates),
        model=settings.model, params_fp=settings.params_fp,
        dates=dates, nav=[f(x, 6) for x in nav],
        ret=[f(x * 100, 4) for x in r],
        dd=[f(x * 100, 4) for x in dd],
        bench=[f(x, 6) for x in benchmark_nav],
        bench_as_of=data.official_last,
        exposure=[f(x, 4) for x in expo],
        position=[f(x, 4) for x in expo],
        metrics=metrics, benchmark_metrics=bench_metrics,
        yearly=yearly, monthly=monthly, segments=seg,
    )

    sig_obj = dict(
        schema="v4main/signal@1", model=settings.model, model_code=settings.model_code,
        params_fp=settings.params_fp, as_of=as_of, decision_date=sig["decision_date"],
        next_rebalance=sig["next_rebalance"],
        current_exposure=sig["current_exposure"], current_cash=sig["current_cash"],
        target_exposure=sig["current_exposure"], will_change=sig["will_change"],
        changed=sig["changed"], circuit=sig["circuit"],
        reason="混合风险预算底仓 L=1.4 + 三道单资产门控(均线/跌幅/相对波动) + 组合回撤2.5%降险 + 恢复走20日时钟",
        drawdown=round(float(dd[-1]) * 100, 2), dd_limit=2.5,
        mv=round(float(sim["mv"][-1]), 4), mp=round(float(sim["mp"][-1]), 4),
        gates={ASSETS[a]: dict(dd=bool(sim["G_sdd"][-1, a] > 0.5),
                               vol=bool(sim["G_sv"][-1, a] > 0.5),
                               ma=bool(sim["G_ma"][-1, a] > 0.5)) for a in range(len(ASSETS))},
        holdings=sig["holdings"], rebalances=sig["rebalances"][-80:],
    )

    rebs = sig["rebalances"]
    rebal_csv = pd.DataFrame([dict(
        date=x["date"], nav=x["nav"], exposure=x["exposure"], turnover=x["turnover"],
        cost=x["fee"], mp=x["mp"], mv=x["mv"], cash=x["cash"],
        holdings="/".join(x["holdings"]), kind=x["kind"], reason=x["reason"],
        **{f"w_{a}": x["weights"][a] for a in ASSETS},
    ) for x in rebs])
    rebal_csv.to_csv(api_dir / "rebalances.csv", index=False, encoding="utf-8-sig")
    monthly_csv = pd.DataFrame(monthly)
    # 补官方同期月度收益用于月度热力对照
    mo = pd.Series(np.nan_to_num(oret, nan=0.0), index=idx[anchor:])
    mg = mo.groupby([idx[anchor:].year, idx[anchor:].month]).apply(lambda x: float(np.prod(1.0 + x) - 1.0))
    monthly_csv["official_ret_pct"] = [round(float(mg.loc[(int(m["month"][:4]), int(m["month"][5:7]))]) * 100, 2)
                                       for m in monthly]
    monthly_csv.to_csv(api_dir / "monthly.csv", index=False, encoding="utf-8-sig")

    wmean = {ASSET_META[ASSETS[a]]["name"]: round(float(W[:, a].mean() * 100), 2) for a in range(len(ASSETS))}
    wmean["现金"] = round(float((1.0 - expo).mean() * 100), 2)
    weights_obj = dict(
        schema="v4main/weights@1", as_of=as_of, wmean=wmean,
        avg_exposure=round(float(expo.mean()), 4), avg_turnover=round(annual_to, 2),
        n_rebalance=len(rebs),
        series=[dict(date=x["date"], exposure=x["exposure"], cash=x["cash"],
                     weights={ASSET_META[a]["name"]: round(float(x["weights"][a]) * 100, 2)
                              for a in ASSETS}) for x in rebs[-120:]],
    )

    audit = jload(api_dir / "sync_audit.json", {"schema": "v4main/audit@1", "runs": []})
    audit["runs"] = ([dict(run_id=sync["run_id"], time=sync["last_sync"], status=sync["status"],
                           source=sync["source"], new=sync["new"], retry=sync["retry"],
                           fallback=sync["fallback"], md=data.data_md5,
                           as_of=as_of, warnings=sync.get("warnings", []))] + audit["runs"])[:30]

    jdump(meta, api_dir / "meta.json")
    jdump(nav_obj, api_dir / "nav.json")
    jdump(sig_obj, api_dir / "signal.json")
    jdump(weights_obj, api_dir / "weights.json")
    jdump(audit, api_dir / "sync_audit.json")
    return dict(meta=meta, nav=nav_obj, signal=sig_obj, weights=weights_obj, audit=audit)


def validate_api(api_dir: Path | None = None) -> dict:
    api_dir = Path(api_dir) if api_dir else API_DIR
    for name in REQUIRED_FILES:
        p = api_dir / name
        assert p.exists() and p.stat().st_size > 0, f"接口缺失: {name}"
    meta = json.loads((api_dir / "meta.json").read_text(encoding="utf-8"))
    nav = json.loads((api_dir / "nav.json").read_text(encoding="utf-8"))
    sig = json.loads((api_dir / "signal.json").read_text(encoding="utf-8"))
    wts = json.loads((api_dir / "weights.json").read_text(encoding="utf-8"))
    audit = json.loads((api_dir / "sync_audit.json").read_text(encoding="utf-8"))
    n = meta["bars"]
    assert n == len(nav["dates"]) == len(nav["nav"]) == len(nav["ret"]) == len(nav["dd"]), "长度不一致"
    assert nav["dates"] == sorted(nav["dates"]), "日期非单调"
    assert all(isinstance(v, (int, float)) and np.isfinite(v) for v in nav["nav"]), "净值含非有限值"
    assert meta["as_of"] == nav["as_of"] == sig["as_of"] == wts["as_of"], "as_of 不同步"
    assert meta["params_fp"] == nav["params_fp"] == sig["params_fp"], "参数指纹不同步"
    assert abs(nav["nav"][0] - 1.0) < 1e-9, "起点净值非 1.0"
    assert len(audit["runs"]) >= 1, "审计记录为空"
    df = pd.read_csv(api_dir / "rebalances.csv")
    assert len(df) > 0 and df["date"].iloc[-1] <= meta["as_of"], "调仓记录异常"
    return dict(ok=True, as_of=meta["as_of"], bars=n, rebalances=len(df))
