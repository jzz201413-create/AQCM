import numpy as np
from aqcm_v2.config import ModelConfig
from aqcm_v2.simulation import simulate_one

def test_integrated_simulation_outputs_finite_results():
    cfg = ModelConfig(n_agents=20)
    result = simulate_one(cfg, {"A": .5, "H": .5, "C": .5},
                          seed=123, n_periods=12)
    assert len(result["factor_results"]) == 3
    for row in result["factor_results"]:
        for key in ("gross_pnl", "spread_cost", "temporary_impact_cost",
                    "net_pnl", "sharpe_per_period"):
            assert np.isfinite(row[key])

def test_wealth_identity_includes_both_execution_costs():
    cfg = ModelConfig(n_agents=20)
    result = simulate_one(cfg, {"A": .5, "H": .5, "C": .5},
                          seed=123, n_periods=12)
    for row in result["factor_results"]:
        assert np.isclose(
            row["net_pnl"],
            row["gross_pnl"] - row["spread_cost"] - row["temporary_impact_cost"]
        )
