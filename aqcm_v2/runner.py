"""Command-line Monte Carlo runner for AQCM v2.0.0-dev.4."""
from __future__ import annotations
import argparse, csv, json
from pathlib import Path
import numpy as np
from .config import ModelConfig
from .experiment import factorial_design
from .simulation import simulate_one

DIAGNOSTIC_METRICS = ["ai_forecast_error_pairwise_corr", "mean_ai_forecast_error_dispersion"]

METRICS = [
    "gross_pnl", "spread_cost", "temporary_impact_cost", "net_pnl",
    "net_return_on_initial_cash", "sharpe_per_period", "max_drawdown",
    "mean_turnover_nav", "mean_market_log_return", "mean_permanent_log_impact",
    "mean_temporary_execution_rate", "max_temporary_execution_rate",
    "temporary_execution_cap_fraction", "mean_order_synchronization",
    "mean_gross_order_flow", "mean_net_order_flow", "ai_forecast_error_pairwise_corr",
    "mean_ai_forecast_error_dispersion", "mean_position_directional_alignment",
    "mean_position_magnitude_overlap", "mean_active_agents", "final_mean_wealth",
    "ledger_max_abs_error"
]

def write_csv(path, rows):
    rows = list(rows)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

def ols_factorial_effects(rows, metric):
    X, y = [], []
    for r in rows:
        a, h, c = float(r["A"]), float(r["H"]), float(r["C"])
        X.append([1, a, h, c, a*h, a*c, h*c, a*h*c])
        y.append(float(r[metric]))
    beta = np.linalg.lstsq(np.asarray(X, float), np.asarray(y, float), rcond=None)[0]
    return dict(zip(["intercept", "A", "H", "C", "AH", "AC", "HC", "AHC"], beta))

def run_experiment(repeats=100, periods=120, agents=100, seed=20261218,
                   output="outputs_dev5", save_daily=True, theta_ai=0.30):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    treatments = factorial_design()
    repeat_rows, daily_rows = [], []
    for rep in range(repeats):
        rep_seed = seed + rep * 100003
        for treatment_id, treatment in enumerate(treatments):
            cfg = ModelConfig(
                n_agents=agents,
                ai_accessibility=treatment["A"],
                information_homogeneity=treatment["H"],
                competition=treatment["C"],
                theta_ai=theta_ai
            )
            result = simulate_one(cfg, treatment, rep_seed, n_periods=periods,
                                  keep_daily=save_daily)
            for fr in result["factor_results"]:
                repeat_rows.append({
                    "repeat": rep + 1, "treatment": treatment_id + 1,
                    "A": treatment["A"], "H": treatment["H"], "C": treatment["C"], "theta_ai": theta_ai,
                    "ai_agents": result["ai_agents"], "factor": fr["factor"],
                    **{m: fr[m] for m in METRICS}
                })
            if save_daily:
                for dr in result["daily_rows"]:
                    daily_rows.append({
                        "repeat": rep + 1, "treatment": treatment_id + 1,
                        "A": treatment["A"], "H": treatment["H"], "C": treatment["C"], "theta_ai": theta_ai,
                        **dr
                    })

    write_csv(out / "repeat_results.csv", repeat_rows)
    if save_daily:
        write_csv(out / "daily_panel.csv", daily_rows)

    summary = []
    for treatment, factor in sorted({(r["treatment"], r["factor"]) for r in repeat_rows}):
        subset = [r for r in repeat_rows if r["treatment"] == treatment and r["factor"] == factor]
        first = subset[0]
        row = {k: first[k] for k in ("treatment", "A", "H", "C", "factor")}
        row["repeats"] = len(subset)
        for metric in METRICS:
            raw_values = [r[metric] for r in subset if r[metric] is not None and np.isfinite(float(r[metric]))]
            values = np.asarray(raw_values, dtype=float)
            row[f"{metric}_mean"] = float(values.mean()) if len(values) else None
            row[f"{metric}_sd"] = float(values.std(ddof=1)) if len(values) > 1 else (0.0 if len(values) == 1 else None)
            row[f"{metric}_se"] = float(values.std(ddof=1) / np.sqrt(len(values))) if len(values) > 1 else (0.0 if len(values) == 1 else None)
        summary.append(row)
    write_csv(out / "scenario_summary.csv", summary)

    effects = []
    for factor in sorted({r["factor"] for r in repeat_rows}):
        subset = [r for r in repeat_rows if r["factor"] == factor]
        for metric in METRICS:
            if metric in DIAGNOSTIC_METRICS:
                # These diagnostics are undefined when A=0, so they are not full-factorial outcomes.
                continue
            effects.append({"factor": factor, "metric": metric,
                            **ols_factorial_effects(subset, metric)})
    write_csv(out / "factorial_effects.csv", effects)

    manifest = {
        "model": "AQCM v2.0.0-dev.5",
        "seed": seed, "repeats": repeats, "periods": periods, "agents": agents, "theta_ai": theta_ai,
        "factor_names": ["MKT", "VALUE", "MOMENTUM"],
        "treatments": treatments,
        "accounting": {
            "wealth": "cash + inventory * reference_mid_price",
            "gross_pnl": "beginning_inventory * change_in_reference_mid_price",
            "spread_cost": "abs(order) * post_trade_mid * half_spread",
            "temporary_impact_cost": "abs(order) * post_trade_mid * transient_execution_rate",
            "temporary_pressure": "eta_g*gross_order_flow/depth + eta_n*abs(net_order_flow)/depth",
            "temporary_state": "state_t = resilience*state_(t-1) + temporary_pressure_t",
            "net_pnl": "gross_pnl - spread_cost - temporary_execution_cost",
            "permanent_impact": "lambda_p*signed_net_order_flow/depth, embedded once in reference mid",
            "order_flow": "gross=sum(abs(order)); net=sum(order); synchronization=abs(net)/gross",
            "position_metrics": "directional alignment and pairwise magnitude overlap are reported separately",
            "ai_forecast_error_pairwise_corr": "mean pairwise Pearson correlation across AI agents' forecast-error time series within each factor and repeat; undefined correlations are omitted",
            "mean_ai_forecast_error_dispersion": "mean within-period cross-sectional sample standard deviation of AI forecast errors"
        },
        "sharpe": "per-period, not annualized; period frequency is unspecified",
        "interpretation": "Stylized synthetic mechanism experiment; not empirically calibrated.",
        "theta_ai": {"definition": "AI forecast-error SD ratio = 1 - theta_ai", "baseline": 0.30},
        "microstructure": {
            "temporary_impact_type": "transient execution concession with geometric resilience decay",
            "resilience": "0=full one-period decay; 1=no decay absent new pressure",
            "ablation_flags": ["enable_permanent_impact", "enable_temporary_impact", "enable_common_ai_error"]
        }
    }
    (out / "run_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"repeat_rows": len(repeat_rows), "daily_rows": len(daily_rows),
            "max_ledger_error": max((float(r["ledger_max_abs_error"]) for r in repeat_rows), default=0.0),
            "output_dir": str(out.resolve())}

def main():
    p = argparse.ArgumentParser(description="AQCM v2.0.0-dev.5 calibration-refinement simulation")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--periods", type=int, default=120)
    p.add_argument("--agents", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--output", default="outputs_dev5")
    p.add_argument("--theta-ai", type=float, default=0.30)
    p.add_argument("--no-daily", action="store_true")
    args = p.parse_args()
    if min(args.repeats, args.periods, args.agents) <= 0:
        p.error("repeats, periods and agents must be positive")
    if not 0 <= args.theta_ai <= 1:
        p.error("--theta-ai must be in [0, 1]")
    result = run_experiment(args.repeats, args.periods, args.agents,
                            args.seed, args.output, not args.no_daily, args.theta_ai)
    print("AQCM v2.0.0-dev.5 completed.")
    for key, value in result.items():
        print(f"{key}: {value}")

if __name__ == "__main__":
    main()
