"""数据接口契约、同源一致性、调仓记录回归测试。"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd

from v4main.api import REQUIRED_FILES, validate_api

ROOT = Path(__file__).resolve().parents[1]
API = ROOT / "data"


def test_api_contract():
    res = validate_api(API)
    assert res["ok"] and res["bars"] > 4000 and res["rebalances"] > 100


def test_api_same_source():
    meta = json.loads((API / "meta.json").read_text(encoding="utf-8"))
    nav = json.loads((API / "nav.json").read_text(encoding="utf-8"))
    sig = json.loads((API / "signal.json").read_text(encoding="utf-8"))
    wts = json.loads((API / "weights.json").read_text(encoding="utf-8"))
    assert meta["as_of"] == nav["as_of"] == sig["as_of"] == wts["as_of"]
    assert meta["params_fp"] == nav["params_fp"] == sig["params_fp"]
    assert nav["dates"][-1] == meta["as_of"]
    assert all(REQUIRED_FILES)
    assert nav["metrics"]["max_drawdown"] <= 3.0
    assert meta["targets"]["mdd_met"] is True


def test_holdings_and_rebalances_consistent():
    sig = json.loads((API / "signal.json").read_text(encoding="utf-8"))
    rebs = pd.read_csv(API / "rebalances.csv")
    assert rebs["date"].iloc[-1] == sig["rebalances"][-1]["date"]
    h = sig["holdings"]
    wsum = sum(x["weight"] for x in h)
    assert abs(wsum - (sig["current_exposure"] + sig["current_cash"])) < 0.05
    assert abs(sig["current_exposure"] + sig["current_cash"] - 100.0) < 0.05
    assert rebs["exposure"].max() <= 1.6 + 1e-9


def test_sync_dry_run():
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "sync_daily.py"), "--dry-run"],
                       capture_output=True, text=True, cwd=ROOT, timeout=120)
    assert r.returncode == 0, r.stderr
    assert "prefix={'2022-12-31': 0.0, '2025-12-31': 0.0}" in r.stdout
