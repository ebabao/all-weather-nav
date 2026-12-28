"""v4-MAIN 引擎回归测试：无未来函数、黄金指标、成本与权重约束。"""
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from v4main.engine import prefix_check, simulate_v4
from v4main.metrics import segment_metrics

GOLDEN = Path(__file__).with_name("golden_v4_main.json")


def test_prefix_no_lookahead(dataset, ctx, settings):
    pc = prefix_check(dataset, ctx, settings.params,
                      fin_rate=settings.fin_rate, cash_rate=settings.cash_rate,
                      fee_rate=settings.fee_rate)
    assert set(pc) >= {"2022-12-31", "2025-12-31"}
    for k, v in pc.items():
        assert v == 0.0, f"截断 {k} 重算出现未来函数差异 {v:.3e}"


def test_golden_metrics_and_daily_digest(dataset, ctx, settings):
    g = json.loads(GOLDEN.read_text(encoding="utf-8"))
    assert settings.params_fp == g["params_fp"]
    sim = simulate_v4(dataset, ctx, settings.params,
                      fin_rate=settings.fin_rate, cash_rate=settings.cash_rate,
                      fee_rate=settings.fee_rate)
    end = int(np.where(dataset.idx <= pd.Timestamp(g["as_of"]))[0][-1] + 1)
    assert end == g["bars"]
    r = sim["ret"][:end]
    # 整数网格量化指纹（1e-9 日收益分辨率，消除 -0.0 符号位与跨 BLAS 1-ULP 微差影响）
    digest = hashlib.sha256(np.rint(r * 1e9).astype(np.int64).tobytes()).hexdigest()
    assert digest == g["ret_sha256"], "逐日收益指纹与黄金基线不一致"
    for d_str, val in g["sample"].items():
        i = int(np.where(dataset.idx == pd.Timestamp(d_str))[0][0])
        assert abs(r[i] - val) < 1e-11, f"抽样日 {d_str} 收益偏离"
    m = segment_metrics(r, dataset.oret[:end], dataset.idx[:end], "2009-12-24", g["as_of"])
    for key, val in g["metrics"].items():
        if isinstance(val, (int, float)):
            assert abs(m[key] - val) < 1e-9, f"黄金指标 {key}: {m[key]} != {val}"
        else:
            assert m[key] == val, f"黄金字段 {key}: {m[key]} != {val}"


def test_determinism(dataset, ctx, settings):
    a = simulate_v4(dataset, ctx, settings.params, fee_rate=settings.fee_rate)
    b = simulate_v4(dataset, ctx, settings.params, fee_rate=settings.fee_rate)
    assert np.array_equal(a["ret"], b["ret"])
    assert np.array_equal(a["W"], b["W"])


def test_weights_and_exposure_bounds(dataset, ctx, settings, sim):
    W = sim["W"]
    p = settings.params
    assert np.all(np.isfinite(W)) and np.all(W >= -1e-12)
    # 事件驱动漂移持仓允许非调仓日未触发资产随价格自然漂移略超 w_cap；
    # 在 20 日全量对齐时钟日，目标权重必须严格不超过单资产上限。
    assert np.all(W[sim["rebal_days"]] <= np.asarray(p["w_cap"])[None, :] + 1e-9)
    assert np.all(W <= np.asarray(p["w_cap"])[None, :] * 1.5 + 1e-9)
    assert np.all(sim["expo"] <= p["gross_cap"] + 1e-9)
    assert np.all(sim["expo"] >= -1e-12)
    assert np.all(np.isfinite(sim["ret"]))


def test_cost_accounting_exact(dataset, ctx, settings, sim):
    """独立重算每一日收益 = 持仓收益 + 融资/现金 Carry - 双边交易费。"""
    R = dataset.R
    W = sim["W"]
    n = dataset.N
    for t in range(1, n, 37):  # 抽样校验，覆盖全期各阶段
        w = W[t]
        wd = W[t - 1] * (1.0 + R[t - 1])
        g = 1.0 + float(R[t - 1] @ W[t - 1])
        if g > 0.5:
            wd = wd / g
        turn = 0.5 * float(np.abs(w - wd).sum())
        ex = float(w.sum())
        carry = (1.0 - ex) * (settings.cash_rate if ex <= 1.0 else settings.fin_rate) / 252.0
        expected = float(R[t] @ w) + carry - turn * 2 * settings.fee_rate
        assert abs(sim["ret"][t] - expected) < 1e-12, f"t={t} 成本公式不一致"
