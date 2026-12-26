"""Mechanism ablation experiment for AQCM v2.0.0-dev.5."""
import argparse, csv
from pathlib import Path
import numpy as np
from aqcm_v2.config import ModelConfig
from aqcm_v2.simulation import simulate_one
from aqcm_v2.experiment import factorial_design

ABLATIONS = {
    "full_model": {},
    "no_permanent_impact": {"enable_permanent_impact": False},
    "no_temporary_impact": {"enable_temporary_impact": False},
    "no_common_ai_error": {"enable_common_ai_error": False},
}

def run(repeats=100, periods=120, agents=100, seed=20261218, output="outputs_ablation_dev5"):
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    rows = []
    for rep in range(repeats):
        rep_seed = seed + rep * 100003
        for name, switches in ABLATIONS.items():
            for treatment in factorial_design():
                A, H, C = treatment["A"], treatment["H"], treatment["C"]
                cfg = ModelConfig(n_agents=agents, ai_accessibility=A,
                                  information_homogeneity=H, competition=C, **switches)
                result = simulate_one(cfg, {"A": A, "H": H, "C": C}, rep_seed,
                                      n_periods=periods, keep_daily=False)
                for fr in result["factor_results"]:
                    rows.append({"repeat": rep+1, "ablation": name, "A": A, "H": H, "C": C,
                                 "factor": fr["factor"], "theta_ai": 0.30, "ai_agents": result["ai_agents"],
                                 **{k: fr[k] for k in ("gross_pnl","spread_cost","temporary_impact_cost",
                                    "net_pnl","mean_order_synchronization","mean_gross_order_flow",
                                    "mean_net_order_flow","mean_permanent_log_impact",
                                    "mean_temporary_execution_rate","max_temporary_execution_rate",
                                    "temporary_execution_cap_fraction")}})
    with open(out/"ablation_repeat_results.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    metrics=[k for k in rows[0] if k not in ("repeat","ablation","A","H","C","factor","ai_agents","theta_ai")]
    summary=[]
    for ab in ABLATIONS:
        for treatment in factorial_design():
            A,H,C=treatment["A"],treatment["H"],treatment["C"]
            for factor in sorted({r["factor"] for r in rows}):
                sub=[r for r in rows if (r["ablation"],r["A"],r["H"],r["C"],r["factor"])==(ab,A,H,C,factor)]
                row={"ablation":ab,"A":A,"H":H,"C":C,"factor":factor,"repeats":len(sub)}
                for m in metrics:
                    v=np.array([r[m] for r in sub],float)
                    row[m+"_mean"]=float(v.mean()); row[m+"_sd"]=float(v.std(ddof=1))
                summary.append(row)
    with open(out/"ablation_summary.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    return {"rows":len(rows),"output":str(out.resolve())}

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--repeats",type=int,default=100); p.add_argument("--periods",type=int,default=120)
    p.add_argument("--agents",type=int,default=100); p.add_argument("--seed",type=int,default=20261218)
    p.add_argument("--output",default="outputs_ablation_dev5")
    a=p.parse_args(); print(run(a.repeats,a.periods,a.agents,a.seed,a.output))
