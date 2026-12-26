import numpy as np
from aqcm_v2.config import ModelConfig
from aqcm_v2.simulation import simulate_one

def test_cash_inventory_ledger_identity_and_finite_metrics():
    cfg = ModelConfig(n_agents=24)
    out = simulate_one(cfg, {"A": .5, "H": .5, "C": .5}, 7, n_periods=20)
    assert out["max_ledger_error"] < 1e-7
    for row in out["factor_results"]:
        assert np.isclose(row["net_pnl"],
                          row["gross_pnl"] - row["spread_cost"] - row["temporary_impact_cost"])
        assert np.isfinite(row["net_return_on_initial_cash"])
        assert row["final_mean_wealth"] > 0

def test_permanent_impact_is_embedded_not_double_charged():
    cfg = ModelConfig(n_agents=30, permanent_impact=.03)
    out = simulate_one(cfg, {"A": 1, "H": 1, "C": 1}, 99, n_periods=25)
    for row in out["factor_results"]:
        assert np.isclose(row["net_pnl"],
                          row["gross_pnl"] - row["spread_cost"] - row["temporary_impact_cost"])
        assert row["ledger_max_abs_error"] < 1e-7

def test_homogeneity_has_no_effect_when_no_ai_agents():
    cfg = ModelConfig(n_agents=20)
    low = simulate_one(cfg, {"A": 0, "H": 0, "C": .5}, 123, n_periods=15, keep_daily=False)
    high = simulate_one(cfg, {"A": 0, "H": 1, "C": .5}, 123, n_periods=15, keep_daily=False)
    for x, y in zip(low["factor_results"], high["factor_results"]):
        assert np.isclose(x["net_pnl"], y["net_pnl"])
