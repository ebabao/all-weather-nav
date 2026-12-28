"""数据完整性与因果性回归测试。"""
import shutil

import numpy as np
import pandas as pd
import pytest

from v4main.config import ASSETS, RAW_DIR
from v4main.data import build_dataset


def test_dataset_integrity(dataset):
    assert dataset.N > 4000
    assert np.all(np.isfinite(dataset.R))
    assert np.all(np.isfinite(dataset.COV))
    assert dataset.valid.shape == (dataset.N, len(ASSETS))
    assert dataset.raw_valid[:, 0].all(), "国开债在扩展日历上不允许缺失"
    assert dataset.official_last <= dataset.bond_last
    assert dataset.data_md5 and len(dataset.data_md5) == 12


def test_bond_missing_hard_gate(tmp_path):
    """国开债在原指数日历上缺失即拒绝回测（硬门禁）。"""
    for p in RAW_DIR.glob("*.csv"):
        shutil.copy2(p, tmp_path / p.name)
    bond = pd.read_csv(tmp_path / "bond.csv")
    bond = bond[bond["date"] != "2026-12-24"]
    bond.to_csv(tmp_path / "bond.csv", index=False, encoding="utf-8-sig")
    with pytest.raises(RuntimeError, match="拒绝回测"):
        build_dataset(tmp_path)


def test_context_causality(dataset, ctx):
    """WB_ERC 的 t 日权重只依赖 t-1 及更早协方差。"""
    erc = ctx["WB_ERC"]
    assert np.all(np.isfinite(erc))
    assert np.all(erc >= -1e-12)
    for t in (501, 1501, 3001, dataset.N - 1):
        assert t % 20 != 0
        assert np.allclose(erc[t], erc[t - 1]), f"非调仓日 {t} 的 ERC 权重不应变化"
