"""Continuous H sensitivity experiment, separate from binary 2^3 factorial OLS."""
from __future__ import annotations
import argparse, csv
from pathlib import Path
import numpy as np
from .config import ModelConfig
from .simulation import simulate_one

def _write(path, rows):
    rows = list(rows)
    if not rows:
        return
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def run_homogeneity_sweep(repeats=100, periods=120, agents=100,
                          h_levels=(0, .25, .5, .75, 1),
                          seed=20261218, output="outputs_h_sweep_dev5", theta_ai=0.30):
    out = Path(output)
    out.mkdir(parents=True, exist_ok=True)
    raw = []
    metrics = ["gross_pnl", "spread_cost", "temporary_impact_cost", "net_pnl",
               "net_return_on_initial_cash", "mean_turnover_nav",
               "mean_order_synchronization", "mean_position_directional_alignment",
               "mean_position_magnitude_overlap", "mean_gross_order_flow", "mean_net_order_flow",
               "mean_permanent_log_impact", "mean_temporary_execution_rate", "max_temporary_execution_rate", "temporary_execution_cap_fraction",
               "ai_forecast_error_pairwise_corr", "mean_ai_forecast_error_dispersion"]
    for rep in range(repeats):
        rep_seed = seed + rep * 100003
        for A in (0.0, 1.0):
            for C in (0.0, 1.0):
                for H in h_levels:
                    treatment = {"A": A, "H": float(H), "C": C}
                    cfg = ModelConfig(n_agents=agents, ai_accessibility=A,
                                      information_homogeneity=float(H), competition=C, theta_ai=theta_ai)
                    result = simulate_one(cfg, treatment, rep_seed,
                                          n_periods=periods, keep_daily=False)
                    for fr in result["factor_results"]:
                        raw.append({"repeat": rep+1, "A": A, "H": float(H), "C": C,
                                    "factor": fr["factor"], **{m: fr[m] for m in metrics}})
    _write(out / "h_sweep_repeat_results.csv", raw)
    summary = []
    keys = sorted({(r["A"], r["H"], r["C"], r["factor"]) for r in raw})
    for A, H, C, factor in keys:
        subset = [r for r in raw if (r["A"],r["H"],r["C"],r["factor"]) == (A,H,C,factor)]
        row = {"A": A, "H": H, "C": C, "factor": factor, "repeats": len(subset)}
        for m in metrics:
            vals = np.asarray([r[m] for r in subset], float)
            row[m+"_mean"] = float(vals.mean())
            row[m+"_sd"] = float(vals.std(ddof=1)) if len(vals)>1 else 0.0
            row[m+"_se"] = float(vals.std(ddof=1)/np.sqrt(len(vals))) if len(vals)>1 else 0.0
        summary.append(row)
    _write(out / "h_sweep_summary.csv", summary)
    print(f"H sweep completed: {len(raw)} repeat-factor rows")
    print(f"Output: {out.resolve()}")
    return {"rows": len(raw), "output_dir": str(out.resolve())}

def main():
    p = argparse.ArgumentParser(description="AQCM continuous information-homogeneity sensitivity sweep")
    p.add_argument("--repeats", type=int, default=100)
    p.add_argument("--periods", type=int, default=120)
    p.add_argument("--agents", type=int, default=100)
    p.add_argument("--seed", type=int, default=20261218)
    p.add_argument("--output", default="outputs_h_sweep_dev5")
    p.add_argument("--theta-ai", type=float, default=0.30)
    args = p.parse_args()
    run_homogeneity_sweep(args.repeats, args.periods, args.agents,
                          seed=args.seed, output=args.output, theta_ai=args.theta_ai)

if __name__ == "__main__":
    main()
