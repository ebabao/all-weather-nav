"""纯因果上下文预计算：均线、滚动高点与 20 日 ERC 单位权重。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize

from .config import K
from .data import Dataset

REBAL = 20


def spinu_erc(cov: np.ndarray, vmask: np.ndarray) -> np.ndarray:
    """Spinu 凸解等风险贡献（解析梯度 L-BFGS-B），与 v3/v4 研究脚本一致。"""
    act = np.where(vmask)[0]
    w = np.zeros(K)
    if len(act) == 0:
        return w
    sub = cov[np.ix_(act, act)] + np.eye(len(act)) * 1e-8
    b = np.ones(len(act)) / len(act)
    w0 = 1.0 / np.sqrt(np.diag(sub))
    w0 /= w0.sum()

    def obj(x):
        return 0.5 * float(x @ sub @ x) - float(np.sum(b * np.log(x)))

    def jac(x):
        return sub @ x - b / x

    res = minimize(obj, w0, jac=jac, method="L-BFGS-B",
                   bounds=[(1e-6, None)] * len(act),
                   options={"maxiter": 300, "ftol": 1e-12, "gtol": 1e-9})
    w[act] = res.x / res.x.sum()
    return w


def build_context(data: Dataset, rebal: int = REBAL) -> dict:
    """t 日权重只使用 t-1 及更早协方差，零前视。"""
    n = data.N
    wb_erc = np.zeros((n, K))
    wc = np.zeros(K)
    for t in range(n):
        if t == 0 or t % rebal == 0:
            tt = max(0, t - 1)
            wc = spinu_erc(data.COV[tt], data.valid[tt])
        wb_erc[t] = wc
    return dict(MA=data.MA, HMAX=data.HMAX, WB_ERC=wb_erc)
