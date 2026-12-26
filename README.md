# AQCM v2.0.0-dev.5 — Calibration refinement

This release adds an independent AI predictive-advantage parameter and structured
sensitivity experiments. It does not claim empirical calibration.

## Core parameter separation
- A: AI accessibility / share of AI agents.
- H: common component in AI forecast errors.
- C: participation intensity.
- theta_ai: AI predictive advantage. AI forecast-error SD is
  `signal_sd * (1 - theta_ai)`. Baseline theta_ai=0.30 reproduces dev.4's
  `ai_error_ratio=0.70` assumption.

## Run (Windows PowerShell)
```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[test]"
python -m pytest -v
python run_experiment.py --repeats 100 --periods 120 --agents 100 --seed 20261218 --theta-ai 0.30 --output outputs_dev5
python run_homogeneity_sweep.py --repeats 100 --periods 120 --agents 100 --seed 20261218 --theta-ai 0.30 --output outputs_h_sweep_dev5
python run_theta_sweep.py --repeats 100 --periods 120 --agents 100 --seed 20261218 --output outputs_theta_sweep_dev5
python run_microstructure_sweep.py --repeats 100 --periods 120 --agents 100 --seed 20261218 --output outputs_microstructure_sweep_dev5
python run_ablation.py --repeats 100 --periods 120 --agents 100 --seed 20261218 --output outputs_ablation_dev5
```

## Microstructure sensitivity grid
Market depth: 50, 100, 200, 400. Joint multiplier on gross and imbalance
temporary-impact coefficients: 0.25, 0.5, 1, 2. The original dev.4 baseline
is depth=100 and multiplier=1. Results are diagnostics, not empirical estimates. The sweep also reports paired H=1 minus H=0 contrasts by repeat in `microstructure_h_contrasts.csv`.

## Interpretation
Synthetic agent-based mechanism experiment. No claim of real-market causal
identification or empirically estimated market-impact parameters.
