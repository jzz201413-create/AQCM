"""Heterogeneous investor population and portfolio adjustment."""
import numpy as np

def assign_ai_agents(n_agents, accessibility, rng, common_uniforms=None):
    if not 0 <= accessibility <= 1:
        raise ValueError("accessibility must be in [0, 1]")
    u = rng.uniform(size=n_agents) if common_uniforms is None else np.asarray(common_uniforms)
    if u.shape != (n_agents,):
        raise ValueError("common_uniforms must have shape (n_agents,)")
    return u < accessibility

def desired_orders(forecasts, positions, active, target_scale, risk_aversion,
                   adjustment_speed, max_position, max_order):
    forecasts = np.asarray(forecasts, float)
    positions = np.asarray(positions, float)
    active = np.asarray(active, bool)
    if not (forecasts.shape == positions.shape == active.shape):
        raise ValueError("forecasts, positions and active must have matching shapes")
    target = np.clip(target_scale * forecasts / risk_aversion, -max_position, max_position)
    orders = adjustment_speed * (target - positions)
    orders = np.clip(orders, -max_order, max_order)
    return np.where(active, orders, 0.0)
