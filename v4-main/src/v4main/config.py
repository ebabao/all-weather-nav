"""配置加载、参数指纹与资产元信息。"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ASSETS = ["bond", "hs300", "spx", "gold", "copper", "crude"]
K = len(ASSETS)

ASSET_META = {
    "bond":   {"name": "中债7-10年国开债", "code": "CBA05201.CS", "role": "利率债", "color": "#b8860b"},
    "hs300":  {"name": "沪深300全收益",   "code": "sh510300",    "role": "A股权益", "color": "#2c5282"},
    "spx":    {"name": "标普500ETF",      "code": "sh513500",    "role": "海外权益", "color": "#4f7fb8"},
    "gold":   {"name": "沪金连续",        "code": "AU0",         "role": "黄金",   "color": "#c98a2b"},
    "copper": {"name": "沪铜连续",        "code": "CU0",         "role": "工业金属", "color": "#7c6bb0"},
    "crude":  {"name": "原油连续",        "code": "SC0/OIL/CL",  "role": "能源",   "color": "#8b6b4a"},
}
CASH_META = {"name": "现金", "code": "CASH", "role": "现金", "color": "#94a3b8"}

ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = ROOT / "config" / "v4_main.json"
RAW_DIR = ROOT / "data" / "raw"
API_DIR = ROOT / "data"


@dataclass(frozen=True)
class Settings:
    model: str
    model_code: str
    engine_version: str
    eval_start: str
    cov_win: int
    fin_rate: float
    cash_rate: float
    fee_rate: float
    fee_note: str
    params: dict[str, Any]
    policy: dict[str, Any]
    raw: dict[str, Any]

    @property
    def params_fp(self) -> str:
        payload = json.dumps(
            {"params": self.params, "fin_rate": self.fin_rate,
             "cash_rate": self.cash_rate, "fee_rate": self.fee_rate,
             "cov_win": self.cov_win, "eval_start": self.eval_start},
            sort_keys=True, ensure_ascii=False, separators=(",", ":"),
        )
        return hashlib.md5(payload.encode("utf-8")).hexdigest()[:10]


def load_settings(path: Path | None = None) -> Settings:
    p = Path(path) if path else CONFIG_PATH
    raw = json.loads(p.read_text(encoding="utf-8"))
    cost = raw["cost"]
    params = raw["params"]
    # 结构校验：所有数组参数长度必须等于资产数
    for key in ("wb_vec", "w_cap", "th", "pk", "rma", "cool", "vk", "ma_in", "ma_out"):
        if len(params[key]) != K:
            raise ValueError(f"参数 {key} 长度 {len(params[key])} != 资产数 {K}")
    return Settings(
        model=raw["model"], model_code=raw["model_code"],
        engine_version=raw["engine_version"], eval_start=raw["eval_start"],
        cov_win=int(raw["cov_win"]),
        fin_rate=float(cost["fin_rate"]), cash_rate=float(cost["cash_rate"]),
        fee_rate=float(cost["fee_rate"]), fee_note=cost["fee_note"],
        params=params, policy=raw["policy"], raw=raw,
    )
