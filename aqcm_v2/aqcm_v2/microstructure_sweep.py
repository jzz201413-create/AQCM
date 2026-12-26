"""Joint sensitivity of market depth and temporary-impact coefficients.

This is a calibration diagnostic, not empirical parameter estimation.
All treatments use common random numbers within each Monte Carlo repeat.
"""
from __future__ import annotations
import argparse, csv
from dataclasses import replace
from pathlib import Path
import numpy as np
from .config import ModelConfig
from .simulation import simulate_one

def _write(path, rows):
    rows=list(rows)
    if rows:
        with open(path,"w",newline="",encoding="utf-8-sig") as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)

def run_microstructure_sweep(repeats=100, periods=120, agents=100, seed=20261218,
        depths=(50.,100.,200.,400.), coefficient_multipliers=(.25,.5,1.,2.),
        output="outputs_microstructure_sweep_dev5"):
    out=Path(output); out.mkdir(parents=True,exist_ok=True)
    rows=[]
    for rep in range(repeats):
        rep_seed=seed+rep*100003
        for depth in depths:
            for mult in coefficient_multipliers:
                for H in (0.0, 1.0):
                    cfg=ModelConfig(n_agents=agents, ai_accessibility=1., information_homogeneity=H,
                        competition=1., market_depth=float(depth),
                        temporary_gross_impact=.025*float(mult),
                        temporary_imbalance_impact=.015*float(mult))
                    result=simulate_one(cfg,{"A":1.,"H":H,"C":1.},rep_seed,
                                        n_periods=periods,keep_daily=False)
                    for fr in result["factor_results"]:
                        rows.append({"repeat":rep+1,"market_depth":depth,
                        "coefficient_multiplier":mult,"H":H,"theta_ai":0.30,"factor":fr["factor"],
                        **{k:fr[k] for k in ("gross_pnl","spread_cost","temporary_impact_cost",
                          "net_pnl","net_return_on_initial_cash","mean_gross_order_flow",
                          "mean_temporary_execution_rate","max_temporary_execution_rate",
                          "temporary_execution_cap_fraction","mean_order_synchronization",
                          "ledger_max_abs_error")}})
    _write(out/"microstructure_sweep_repeat_results.csv",rows)
    metrics=[k for k in rows[0] if k not in ("repeat","market_depth","coefficient_multiplier","H","theta_ai","factor")]
    summary=[]
    for depth in depths:
        for mult in coefficient_multipliers:
            for H in (0.0, 1.0):
                for factor in sorted({r["factor"] for r in rows}):
                    sub=[r for r in rows if r["market_depth"]==depth and
                         r["coefficient_multiplier"]==mult and r["H"]==H and
                         r["factor"]==factor]
                    row={"market_depth":depth,"coefficient_multiplier":mult,"H":H,
                         "factor":factor,"repeats":len(sub)}
                    for m in metrics:
                        v=np.asarray([r[m] for r in sub],float)
                        row[m+"_mean"]=float(v.mean())
                        row[m+"_sd"]=float(v.std(ddof=1)) if len(v)>1 else 0.
                        row[m+"_se"]=float(v.std(ddof=1)/np.sqrt(len(v))) if len(v)>1 else 0.
                    summary.append(row)
    _write(out/"microstructure_sweep_summary.csv",summary)

    # Paired H=1 minus H=0 contrasts, using repeat as the inferential unit.
    contrast_metrics=("net_pnl","temporary_impact_cost","gross_pnl",
                      "mean_temporary_execution_rate","max_temporary_execution_rate",
                      "temporary_execution_cap_fraction","mean_order_synchronization")
    contrasts=[]
    for depth in depths:
        for mult in coefficient_multipliers:
            for factor in sorted({r["factor"] for r in rows}):
                paired=[]
                for rep in range(1,repeats+1):
                    r0=next(r for r in rows if r["repeat"]==rep and r["market_depth"]==depth
                            and r["coefficient_multiplier"]==mult and r["H"]==0.0 and r["factor"]==factor)
                    r1=next(r for r in rows if r["repeat"]==rep and r["market_depth"]==depth
                            and r["coefficient_multiplier"]==mult and r["H"]==1.0 and r["factor"]==factor)
                    paired.append((r0,r1))
                row={"market_depth":depth,"coefficient_multiplier":mult,
                     "factor":factor,"repeats":len(paired)}
                for metric in contrast_metrics:
                    d=np.asarray([b[metric]-a[metric] for a,b in paired],float)
                    sd=float(d.std(ddof=1)) if len(d)>1 else 0.0
                    se=sd/np.sqrt(len(d)) if len(d)>1 else 0.0
                    row[metric+"_H1_minus_H0_mean"]=float(d.mean())
                    row[metric+"_sd"]=sd
                    row[metric+"_se"]=float(se)
                    row[metric+"_ci95_low"]=float(d.mean()-1.96*se)
                    row[metric+"_ci95_high"]=float(d.mean()+1.96*se)
                contrasts.append(row)
    _write(out/"microstructure_h_contrasts.csv",contrasts)
    return {"rows":len(rows),"output_dir":str(out.resolve())}

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--repeats",type=int,default=100); ap.add_argument("--periods",type=int,default=120)
    ap.add_argument("--agents",type=int,default=100); ap.add_argument("--seed",type=int,default=20261218)
    ap.add_argument("--output",default="outputs_microstructure_sweep_dev5")
    a=ap.parse_args()
    print(run_microstructure_sweep(a.repeats,a.periods,a.agents,a.seed,output=a.output))
if __name__=="__main__": main()
