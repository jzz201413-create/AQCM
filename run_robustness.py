"""AQCM v2 dev.5 robustness suite.

Runs baseline 2^3 factorial and continuous H sweep under alternative seeds,
period horizons, and agent populations. Outputs are isolated by scenario.
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from aqcm_v2.runner import run_experiment
from aqcm_v2.homogeneity_sweep import run_homogeneity_sweep

BASE_SEED = 20261225


def build_scenarios(suite: str):
    scenarios = {
        "seed_20270101": {"seed": 20270101, "periods": 120, "agents": 100, "group": "seed"},
        "seed_20270102": {"seed": 20270102, "periods": 120, "agents": 100, "group": "seed"},
        "horizon_60": {"seed": BASE_SEED, "periods": 60, "agents": 100, "group": "horizon"},
        "horizon_240": {"seed": BASE_SEED, "periods": 240, "agents": 100, "group": "horizon"},
        "agents_50": {"seed": BASE_SEED, "periods": 120, "agents": 50, "group": "agents"},
        "agents_200": {"seed": BASE_SEED, "periods": 120, "agents": 200, "group": "agents"},
    }
    if suite == "all":
        return scenarios
    return {k: v for k, v in scenarios.items() if v["group"] == suite}


def main():
    parser = argparse.ArgumentParser(description="AQCM robustness experiments")
    parser.add_argument("--repeats", type=int, default=50,
                        help="Independent Monte Carlo repetitions per robustness setting (default: 50)")
    parser.add_argument("--seed", type=int, default=BASE_SEED,
                        help="Reference seed for horizon and population scenarios")
    parser.add_argument("--output", default="outputs_robustness")
    parser.add_argument("--suite", choices=["all", "seed", "horizon", "agents"], default="all")
    parser.add_argument("--smoke", action="store_true",
                        help="Fast structural check: 2 repeats, 8 periods, 20 agents")
    args = parser.parse_args()

    if args.repeats < 1:
        parser.error("--repeats must be >= 1")
    repeats = 2 if args.smoke else args.repeats
    if args.smoke:
        scenarios = build_scenarios(args.suite)
        for item in scenarios.values():
            item["periods"] = 8
            item["agents"] = 20
    else:
        scenarios = build_scenarios(args.suite)

    # Allow the caller to change the reference seed for horizon/population tests.
    for item in scenarios.values():
        if item["group"] in ("horizon", "agents"):
            item["seed"] = args.seed

    root = Path(args.output)
    root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "model": "AQCM v2.0.0-dev.5",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "suite": args.suite,
        "repeats": repeats,
        "reference_seed": args.seed,
        "baseline_reference": {
            "seed": args.seed, "periods": 120, "agents": 100,
            "main_experiment_directory": "outputs_dev6"
        },
        "scenarios": scenarios,
        "families": ["baseline_factorial", "information_homogeneity_sweep"],
        "notes": [
            "Robustness runs are separate from primary outputs_dev6 and never overwrite them.",
            "Baseline diagnostic metrics are undefined when A=0.",
            "Independent repeat is the statistical inference unit.",
            "Robustness runs use 50 repeats by default; use --repeats 100 for matching primary precision."
        ]
    }
    (root / "robustness_manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )

    for name, cfg in scenarios.items():
        print(f"\n=== {name}: seed={cfg['seed']}, periods={cfg['periods']}, agents={cfg['agents']} ===", flush=True)
        base_out = root / name / "baseline"
        h_out = root / name / "homogeneity"

        base_result = run_experiment(
            repeats=repeats,
            periods=cfg["periods"],
            agents=cfg["agents"],
            seed=cfg["seed"],
            output=str(base_out),
            save_daily=False,
            theta_ai=0.30,
        )
        print(f"Baseline complete: {base_result}", flush=True)

        h_result = run_homogeneity_sweep(
            repeats=repeats,
            periods=cfg["periods"],
            agents=cfg["agents"],
            seed=cfg["seed"],
            output=str(h_out),
            theta_ai=0.30,
        )
        print(f"H sweep complete: {h_result}", flush=True)

        scenario_manifest = {
            **cfg,
            "repeats": repeats,
            "theta_ai": 0.30,
            "baseline_result": base_result,
            "homogeneity_result": h_result,
        }
        (root / name / "scenario_manifest.json").write_text(
            json.dumps(scenario_manifest, indent=2), encoding="utf-8"
        )

    print(f"\nROBUSTNESS SUITE COMPLETE: {root.resolve()}", flush=True)


if __name__ == "__main__":
    main()
