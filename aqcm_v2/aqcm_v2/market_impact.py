"""Separated permanent-price and transient-execution impact primitives."""

def update_market_impact(signed_net_flow, gross_flow, depth,
                         permanent_coefficient, gross_temporary_coefficient,
                         imbalance_temporary_coefficient, previous_state,
                         resilience, enable_permanent=True,
                         enable_temporary=True, execution_rate_cap=0.10):
    if depth <= 0:
        raise ValueError("depth must be positive")
    if not 0 <= resilience <= 1:
        raise ValueError("resilience must be in [0, 1]")
    if gross_flow < 0:
        raise ValueError("gross_flow cannot be negative")
    permanent = (permanent_coefficient * signed_net_flow / depth
                 if enable_permanent else 0.0)
    pressure = (gross_temporary_coefficient * gross_flow / depth
                + imbalance_temporary_coefficient * abs(signed_net_flow) / depth
                if enable_temporary else 0.0)
    state = resilience * previous_state + pressure if enable_temporary else 0.0
    execution_rate = min(max(float(state), 0.0), execution_rate_cap)
    return {
        "permanent_log_impact": float(permanent),
        "temporary_pressure": float(pressure),
        "temporary_state": float(state),
        "temporary_execution_rate": float(execution_rate),
    }
