"""AI predictive-advantage sensitivity, separated from A and H."""
from __future__ import annotations
import argparse,csv
from pathlib import Path
import numpy as np
from .config import ModelConfig
from .simulation import simulate_one

def run_theta_sweep(repeats=100,periods=120,agents=100,seed=20261218,
                    theta_levels=(0.,.15,.30,.45,.60),output="outputs_theta_sweep_dev5"):
    out=Path(output); out.mkdir(parents=True,exist_ok=True); rows=[]
    for rep in range(repeats):
        rseed=seed+rep*100003
        for theta in theta_levels:
            for H in (0.,1.):
                for C in (0.,1.):
                    A=1.
                    cfg=ModelConfig(n_agents=agents,ai_accessibility=A,
                        information_homogeneity=H,competition=C,theta_ai=float(theta))
                    result=simulate_one(cfg,{"A":A,"H":H,"C":C},rseed,
                                        n_periods=periods,keep_daily=False)
                    for fr in result["factor_results"]:
                        rows.append({"repeat":rep+1,"A":A,"H":H,"C":C,
                            "theta_ai":theta,"factor":fr["factor"],
                            **{k:fr[k] for k in ("gross_pnl","spread_cost","temporary_impact_cost",
                              "net_pnl","mean_order_synchronization","mean_gross_order_flow",
                              "mean_temporary_execution_rate")}})
    with open(out/"theta_sweep_repeat_results.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    metrics=[k for k in rows[0] if k not in ("repeat","A","H","C","theta_ai","factor")]
    summary=[]
    for theta in theta_levels:
        for H in (0.,1.):
            for C in (0.,1.):
                for factor in sorted({r["factor"] for r in rows}):
                    sub=[r for r in rows if r["theta_ai"]==theta and r["H"]==H and r["C"]==C and r["factor"]==factor]
                    row={"theta_ai":theta,"H":H,"C":C,"factor":factor,"repeats":len(sub)}
                    for m in metrics:
                        v=np.asarray([r[m] for r in sub],float)
                        row[m+"_mean"]=float(v.mean()); row[m+"_sd"]=float(v.std(ddof=1))
                        row[m+"_se"]=float(v.std(ddof=1)/np.sqrt(len(v)))
                    summary.append(row)
    with open(out/"theta_sweep_summary.csv","w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    return {"rows":len(rows),"output_dir":str(out.resolve())}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repeats",type=int,default=100); ap.add_argument("--periods",type=int,default=120)
    ap.add_argument("--agents",type=int,default=100); ap.add_argument("--seed",type=int,default=20261218)
    ap.add_argument("--output",default="outputs_theta_sweep_dev5")
    a=ap.parse_args(); print(run_theta_sweep(a.repeats,a.periods,a.agents,a.seed,output=a.output))
if __name__=="__main__": main()
