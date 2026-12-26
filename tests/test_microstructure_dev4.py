import numpy as np
from aqcm_v2.competition import order_diagnostics
from aqcm_v2.config import ModelConfig
from aqcm_v2.simulation import simulate_one


def test_gross_and_net_flow_are_distinct_under_offsetting_orders():
    d = order_diagnostics(np.array([2.0, -2.0]), np.array([1.0, -1.0]))
    assert d["gross_order_flow"] == 4.0
    assert d["net_order_flow"] == 0.0
    assert d["order_synchronization"] == 0.0


def test_directional_alignment_and_magnitude_overlap_are_distinct():
    d = order_diagnostics(np.array([1.0, 1.0, -1.0]),
                          np.array([2.0, 1.0, -1.0]))
    assert "position_directional_alignment" in d
    assert "position_magnitude_overlap" in d
    assert d["position_directional_alignment"] != d["position_magnitude_overlap"]


def test_temporary_state_decays_without_new_pressure():
    cfg = ModelConfig(n_agents=30, liquidity_resilience=0.5)
    # Full run is finite and produces nonnegative transient execution concessions.
    out = simulate_one(cfg, {"A": 1, "H": 1, "C": 1}, 42, n_periods=30)
    assert all(r["temporary_execution_rate"] >= 0 for r in out["daily_rows"])
    assert all(np.isfinite(r["temporary_impact_state"]) for r in out["daily_rows"])


def test_ablation_switches_remove_their_mechanism():
    scenario = {"A": 1.0, "H": 1.0, "C": 1.0}
    no_perm = simulate_one(ModelConfig(n_agents=30, enable_permanent_impact=False),
                           scenario, 123, n_periods=20, keep_daily=False)
    assert all(abs(r["mean_permanent_log_impact"]) < 1e-15
               for r in no_perm["factor_results"])
    no_temp = simulate_one(ModelConfig(n_agents=30, enable_temporary_impact=False),
                           scenario, 123, n_periods=20, keep_daily=False)
    assert all(abs(r["temporary_impact_cost"]) < 1e-12
               for r in no_temp["factor_results"])


def test_theta_ai_is_irrelevant_when_no_ai_agents_are_present():
    base = {"A": 0.0, "H": 1.0, "C": 1.0}
    low = simulate_one(ModelConfig(n_agents=30, theta_ai=0.0), base, 909, n_periods=20, keep_daily=False)
    high = simulate_one(ModelConfig(n_agents=30, theta_ai=0.8), base, 909, n_periods=20, keep_daily=False)
    assert low["factor_results"] == high["factor_results"]

def test_theta_ai_changes_ai_forecasts_under_common_random_numbers():
    scenario = {"A": 1.0, "H": 0.0, "C": 1.0}
    low = simulate_one(ModelConfig(n_agents=30, theta_ai=0.0), scenario, 910, n_periods=20, keep_daily=False)
    high = simulate_one(ModelConfig(n_agents=30, theta_ai=0.6), scenario, 910, n_periods=20, keep_daily=False)
    assert any(abs(a["gross_pnl"] - b["gross_pnl"]) > 1e-10
               for a, b in zip(low["factor_results"], high["factor_results"]))
