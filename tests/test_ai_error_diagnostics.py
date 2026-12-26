import numpy as np
from aqcm_v2.config import ModelConfig
from aqcm_v2.simulation import simulate_one


def test_ai_error_pairwise_correlation_tracks_homogeneity():
    scenario = {"A": 1.0, "H": 0.0, "C": 0.5}
    low = simulate_one(ModelConfig(n_agents=40), scenario, 1234, n_periods=120, keep_daily=False)
    scenario["H"] = 1.0
    high = simulate_one(ModelConfig(n_agents=40), scenario, 1234, n_periods=120, keep_daily=False)
    low_corr = np.mean([r["ai_forecast_error_pairwise_corr"] for r in low["factor_results"]])
    high_corr = np.mean([r["ai_forecast_error_pairwise_corr"] for r in high["factor_results"]])
    assert abs(low_corr) < 0.25
    assert high_corr > 0.999999


def test_ai_error_dispersion_decreases_with_predictive_advantage():
    scenario = {"A": 1.0, "H": 0.5, "C": 0.5}
    low = simulate_one(ModelConfig(n_agents=40, theta_ai=0.0), scenario, 4321, n_periods=80, keep_daily=False)
    high = simulate_one(ModelConfig(n_agents=40, theta_ai=0.6), scenario, 4321, n_periods=80, keep_daily=False)
    low_sd = np.mean([r["mean_ai_forecast_error_dispersion"] for r in low["factor_results"]])
    high_sd = np.mean([r["mean_ai_forecast_error_dispersion"] for r in high["factor_results"]])
    assert high_sd < low_sd


def test_homogeneity_sweep_exports_ai_error_diagnostics(tmp_path):
    from aqcm_v2.homogeneity_sweep import run_homogeneity_sweep
    import csv

    out = tmp_path / "h_sweep"
    run_homogeneity_sweep(
        repeats=2, periods=20, agents=20, h_levels=(0.0, 1.0),
        seed=9876, output=out, theta_ai=0.30
    )
    with (out / "h_sweep_repeat_results.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    with (out / "h_sweep_summary.csv").open(encoding="utf-8-sig", newline="") as f:
        summary = list(csv.DictReader(f))

    for column in ("ai_forecast_error_pairwise_corr", "mean_ai_forecast_error_dispersion"):
        assert column in rows[0]
        assert column + "_mean" in summary[0]
        ai_rows = [r for r in rows if float(r["A"]) == 1.0]
        assert all(r[column] != "" for r in ai_rows)
        no_ai_rows = [r for r in rows if float(r["A"]) == 0.0]
        assert all(r[column] == "" for r in no_ai_rows)
