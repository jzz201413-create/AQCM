"""AQCM v2.0.0-dev.4 market simulation with separated flow channels."""
from __future__ import annotations
import numpy as np
from .config import ModelConfig
from .agents import assign_ai_agents, desired_orders
from .competition import activate_agents, order_diagnostics
from .market_impact import update_market_impact
from .information import generate_forecasts

DEFAULT_FACTORS = ("MKT", "VALUE", "MOMENTUM")


def _max_drawdown(returns):
    wealth = np.cumprod(1.0 + np.asarray(returns, dtype=float))
    peaks = np.maximum.accumulate(np.r_[1.0, wealth])
    return float(np.min(wealth / peaks[1:] - 1.0)) if len(wealth) else 0.0


def simulate_one(config: ModelConfig, scenario: dict, seed: int,
                 n_periods: int = 120, factor_names=DEFAULT_FACTORS,
                 keep_daily: bool = True):
    """Simulate one repeat/treatment with auditable cash-and-inventory accounting.

    Permanent impact changes the reference mid-price once through signed net flow.
    Temporary impact is a transient execution concession, driven separately by
    gross activity and absolute net imbalance. Its state decays geometrically.
    Neither impact component is deducted twice in the wealth ledger.
    """
    cfg = config.validate()
    A, H, C = (float(scenario[k]) for k in ("A", "H", "C"))
    if any(not 0 <= x <= 1 for x in (A, H, C)):
        raise ValueError("A, H and C must be in [0, 1]")
    if n_periods < 2:
        raise ValueError("n_periods must be >= 2")
    n, nf = cfg.n_agents, len(factor_names)
    rng = np.random.default_rng(seed)

    # Common random numbers across treatments.
    ai_uniforms = rng.uniform(size=n)
    activity_uniforms = rng.uniform(size=(n_periods, n))
    common_shocks = rng.normal(size=(n_periods, nf))
    idio_shocks = rng.normal(size=(n_periods, nf, n))
    fundamental_shocks = rng.normal(0.0, 0.012, size=(n_periods, nf))
    expected_shocks = rng.normal(0.0, 0.0008, size=(n_periods, nf))

    ai_mask = assign_ai_agents(n, A, rng, common_uniforms=ai_uniforms)
    active_probability = cfg.base_activity_rate + C * (
        cfg.max_activity_rate - cfg.base_activity_rate)

    alpha_bar = np.resize(np.array([0.0030, 0.0015, 0.0020]), nf)
    alpha_phi = np.resize(np.array([0.45, 0.25, 0.35]), nf)
    expected = alpha_bar.copy()

    initial_cash = 10000.0
    cash = np.full((n, nf), initial_cash, dtype=float)
    inventory = np.zeros((n, nf), dtype=float)
    mid_price = np.full(nf, 100.0, dtype=float)
    temporary_state = np.zeros(nf, dtype=float)

    daily_rows = []
    agent_pnl = np.zeros((n, nf))
    agent_gross = np.zeros((n, nf))
    agent_spread = np.zeros((n, nf))
    agent_temporary = np.zeros((n, nf))
    turnover = np.zeros((n_periods, nf))
    net_returns = np.zeros((n_periods, nf))
    market_returns = np.zeros((n_periods, nf))
    sync = np.zeros((n_periods, nf))
    direction_alignment = np.zeros((n_periods, nf))
    magnitude_overlap = np.zeros((n_periods, nf))
    active_count = np.zeros((n_periods, nf))
    permanent_series = np.zeros((n_periods, nf))
    temporary_rate_series = np.zeros((n_periods, nf))
    gross_flow_series = np.zeros((n_periods, nf))
    net_flow_series = np.zeros((n_periods, nf))
    max_ledger_error = 0.0
    # Retain AI forecast errors to estimate realized cross-agent dependence over time.
    ai_error_history = np.full((n_periods, nf, n), np.nan, dtype=float)
    ai_error_cross_section_sd = np.full((n_periods, nf), np.nan, dtype=float)
    ai_error_cross_section_mean = np.full((n_periods, nf), np.nan, dtype=float)

    for t in range(n_periods):
        expected = alpha_bar + alpha_phi * (expected - alpha_bar) + expected_shocks[t]
        fundamental_log_return = expected + fundamental_shocks[t]
        forecasts = np.empty((n, nf), dtype=float)
        for f in range(nf):
            h_effective = H if cfg.enable_common_ai_error else 0.0
            forecasts[:, f], errors = generate_forecasts(
                expected_return=expected[f], n_agents=n, ai_mask=ai_mask,
                homogeneity=h_effective, signal_sd=cfg.signal_sd,
                theta_ai=cfg.theta_ai, rng=rng,
                common_shock=common_shocks[t, f],
                idiosyncratic_shocks=idio_shocks[t, f])
            if ai_mask.sum() >= 2:
                ai_error_history[t, f, ai_mask] = errors[ai_mask]
                ai_error_cross_section_sd[t, f] = float(np.std(errors[ai_mask], ddof=1))
                ai_error_cross_section_mean[t, f] = float(np.mean(errors[ai_mask]))

        active = activity_uniforms[t] < active_probability
        orders_all = np.zeros((n, nf))
        for f in range(nf):
            orders_all[:, f] = desired_orders(
                forecasts[:, f], inventory[:, f], active, cfg.target_scale,
                cfg.risk_aversion, cfg.adjustment_speed, cfg.max_position,
                cfg.max_order)

        for f in range(nf):
            old_mid = float(mid_price[f])
            old_inventory = inventory[:, f].copy()
            old_cash = cash[:, f].copy()
            old_wealth = old_cash + old_inventory * old_mid
            order = orders_all[:, f]
            gross_flow = float(np.abs(order).sum())
            signed_flow = float(order.sum())
            net_imbalance = abs(signed_flow)

            impact = update_market_impact(
                signed_net_flow=signed_flow, gross_flow=gross_flow,
                depth=cfg.market_depth, permanent_coefficient=cfg.permanent_impact,
                gross_temporary_coefficient=cfg.temporary_gross_impact,
                imbalance_temporary_coefficient=cfg.temporary_imbalance_impact,
                previous_state=temporary_state[f], resilience=cfg.liquidity_resilience,
                enable_permanent=cfg.enable_permanent_impact,
                enable_temporary=cfg.enable_temporary_impact,
                execution_rate_cap=cfg.execution_rate_cap)
            permanent_log_impact = impact["permanent_log_impact"]
            fundamental_mid = old_mid * np.exp(float(fundamental_log_return[f]))
            new_mid = fundamental_mid * np.exp(permanent_log_impact)
            market_log_return = float(np.log(new_mid / old_mid))
            pressure = impact["temporary_pressure"]
            temporary_state[f] = impact["temporary_state"]
            temporary_rate = impact["temporary_execution_rate"]

            concession = cfg.half_spread + temporary_rate
            execution_prices = new_mid * (1.0 + np.sign(order) * concession)
            new_cash = old_cash - order * execution_prices
            new_inventory = old_inventory + order
            new_wealth = new_cash + new_inventory * new_mid

            gross_pnl_agent = old_inventory * (new_mid - old_mid)
            spread_cost_agent = np.abs(order) * new_mid * cfg.half_spread
            temporary_cost_agent = np.abs(order) * new_mid * temporary_rate
            net_pnl_agent = gross_pnl_agent - spread_cost_agent - temporary_cost_agent

            ledger_error = float(np.max(np.abs(
                (new_wealth - old_wealth) - net_pnl_agent)))
            max_ledger_error = max(max_ledger_error, ledger_error)
            if ledger_error > 1e-7:
                raise ArithmeticError(f"Wealth ledger identity failed: {ledger_error}")

            cash[:, f], inventory[:, f], mid_price[f] = new_cash, new_inventory, new_mid
            agent_pnl[:, f] += net_pnl_agent
            agent_gross[:, f] += gross_pnl_agent
            agent_spread[:, f] += spread_cost_agent
            agent_temporary[:, f] += temporary_cost_agent
            net_returns[t, f] = float(net_pnl_agent.mean() / initial_cash)
            turnover[t, f] = float(np.mean(np.abs(order) * new_mid / initial_cash))
            market_returns[t, f] = market_log_return
            permanent_series[t, f] = permanent_log_impact
            temporary_rate_series[t, f] = temporary_rate
            gross_flow_series[t, f] = gross_flow
            net_flow_series[t, f] = signed_flow

            d = order_diagnostics(order, old_inventory)
            sync[t, f] = d["order_synchronization"]
            direction_alignment[t, f] = d["position_directional_alignment"]
            magnitude_overlap[t, f] = d["position_magnitude_overlap"]
            active_count[t, f] = d["active_agents"]

            if keep_daily:
                daily_rows.append({
                    "period": t, "factor": factor_names[f],
                    "fundamental_log_return": float(fundamental_log_return[f]),
                    "market_log_return": market_log_return,
                    "permanent_log_impact": permanent_log_impact,
                    "gross_order_flow": gross_flow,
                    "net_order_flow": signed_flow,
                    "order_imbalance_ratio": net_imbalance / gross_flow if gross_flow else 0.0,
                    "temporary_pressure_input": pressure,
                    "temporary_impact_state": temporary_state[f],
                    "temporary_execution_rate": temporary_rate,
                    "mean_gross_pnl": float(gross_pnl_agent.mean()),
                    "mean_spread_cost": float(spread_cost_agent.mean()),
                    "mean_temporary_cost": float(temporary_cost_agent.mean()),
                    "mean_net_pnl": float(net_pnl_agent.mean()),
                    "mean_turnover_nav": turnover[t, f],
                    "active_agents": d["active_agents"],
                    "order_synchronization": d["order_synchronization"],
                    "ai_forecast_error_cross_section_sd": ai_error_cross_section_sd[t, f],
                    "ai_forecast_error_cross_section_mean": ai_error_cross_section_mean[t, f],
                    "position_directional_alignment": d["position_directional_alignment"],
                    "position_magnitude_overlap": d["position_magnitude_overlap"],
                    "position_hhi": d["position_hhi"],
                    "mean_inventory": float(new_inventory.mean()),
                    "mean_cash": float(new_cash.mean()),
                    "mean_wealth": float(new_wealth.mean()),
                    "ledger_max_abs_error": ledger_error,
                })

    factor_results = []
    for f, name in enumerate(factor_names):
        # Average pairwise correlations of AI agents' error time series.
        # Correlation is undefined when theta_ai=1 (zero error variance), so NaN is retained.
        ai_corrs = []
        ai_indices = np.flatnonzero(ai_mask)
        if len(ai_indices) >= 2:
            for i in range(len(ai_indices) - 1):
                x = ai_error_history[:, f, ai_indices[i]]
                for j in range(i + 1, len(ai_indices)):
                    y = ai_error_history[:, f, ai_indices[j]]
                    if np.std(x) > 1e-15 and np.std(y) > 1e-15:
                        ai_corrs.append(float(np.corrcoef(x, y)[0, 1]))
        ai_error_corr = float(np.mean(ai_corrs)) if ai_corrs else None
        ai_dispersion = float(np.nanmean(ai_error_cross_section_sd[:, f])) if len(ai_indices) >= 2 else None
        gross = float(agent_gross[:, f].mean())
        spread = float(agent_spread[:, f].mean())
        temporary = float(agent_temporary[:, f].mean())
        net = float(agent_pnl[:, f].mean())
        sd = float(net_returns[:, f].std(ddof=1))
        factor_results.append({
            "factor": name, "gross_pnl": gross, "spread_cost": spread,
            "temporary_impact_cost": temporary, "net_pnl": net,
            "net_return_on_initial_cash": net / initial_cash,
            "sharpe_per_period": float(net_returns[:, f].mean() / sd) if sd > 1e-12 else 0.0,
            "max_drawdown": _max_drawdown(net_returns[:, f]),
            "mean_turnover_nav": float(turnover[:, f].mean()),
            "mean_market_log_return": float(market_returns[:, f].mean()),
            "mean_permanent_log_impact": float(permanent_series[:, f].mean()),
            "mean_temporary_execution_rate": float(temporary_rate_series[:, f].mean()),
            "max_temporary_execution_rate": float(temporary_rate_series[:, f].max()),
            "temporary_execution_cap_fraction": float(np.mean(temporary_rate_series[:, f] >= cfg.execution_rate_cap - 1e-12)),
            "mean_gross_order_flow": float(gross_flow_series[:, f].mean()),
            "mean_net_order_flow": float(net_flow_series[:, f].mean()),
            "mean_order_synchronization": float(sync[:, f].mean()),
            "ai_forecast_error_pairwise_corr": ai_error_corr,
            "mean_ai_forecast_error_dispersion": ai_dispersion,
            "mean_position_directional_alignment": float(direction_alignment[:, f].mean()),
            "mean_position_magnitude_overlap": float(magnitude_overlap[:, f].mean()),
            "mean_active_agents": float(active_count[:, f].mean()),
            "final_mean_wealth": float((cash[:, f] + inventory[:, f] * mid_price[f]).mean()),
            "ledger_max_abs_error": max_ledger_error,
        })

    return {"factor_results": factor_results, "daily_rows": daily_rows,
            "ai_agents": int(ai_mask.sum()), "n_agents": n,
            "max_ledger_error": max_ledger_error}
