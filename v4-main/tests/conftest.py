import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from v4main.config import RAW_DIR, load_settings  # noqa: E402
from v4main.context import build_context  # noqa: E402
from v4main.data import build_dataset  # noqa: E402


@pytest.fixture(scope="session")
def settings():
    return load_settings()


@pytest.fixture(scope="session")
def dataset(settings):
    return build_dataset(RAW_DIR, cov_win=settings.cov_win, eval_start=settings.eval_start)


@pytest.fixture(scope="session")
def ctx(dataset):
    return build_context(dataset)


@pytest.fixture(scope="session")
def sim(dataset, ctx, settings):
    from v4main.engine import simulate_v4
    return simulate_v4(dataset, ctx, settings.params,
                       fin_rate=settings.fin_rate, cash_rate=settings.cash_rate,
                       fee_rate=settings.fee_rate)

