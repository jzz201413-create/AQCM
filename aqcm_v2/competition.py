"""Competition channel and non-equivalent order/position diagnostics."""
import numpy as np


def activity_probability(competition, base_rate, max_rate):
    """C controls market participation intensity."""
    if not 0 <= competition <= 1:
        raise ValueError("competition must be in [0, 1]")
    if not 0 <= base_rate <= max_rate <= 1:
        raise ValueError("Require 0 <= base_rate <= max_rate <= 1")
    return base_rate + competition * (max_rate - base_rate)


def activate_agents(n_agents, competition, base_rate, max_rate, rng,
                    common_uniforms=None):
    p = activity_probability(competition, base_rate, max_rate)
    u = rng.uniform(size=n_agents) if common_uniforms is None else np.asarray(common_uniforms)
    if u.shape != (n_agents,):
        raise ValueError("common_uniforms must have shape (n_agents,)")
    return u < p


def order_diagnostics(orders, positions):
    """Return flow, synchronization, directional alignment and magnitude overlap.

    Magnitude overlap is the mean pairwise min(|q_i|,|q_j|)/max(|q_i|,|q_j|)
    among agents with non-zero positions. It is a scalar-sleeve concentration
    diagnostic, not a multi-asset Jaccard portfolio-overlap measure.
    """
    orders = np.asarray(orders, dtype=float)
    positions = np.asarray(positions, dtype=float)
    gross_order = float(np.abs(orders).sum())
    net_order = float(orders.sum())
    gross_position = float(np.abs(positions).sum())
    nonzero = np.abs(positions[np.abs(positions) > 1e-12])
    if len(nonzero) >= 2:
        i, j = np.triu_indices(len(nonzero), 1)
        # Pairwise scale overlap, invariant to common position scaling.
        overlap = float(np.mean(np.minimum(nonzero[i], nonzero[j]) /
                                 np.maximum(nonzero[i], nonzero[j])))
    else:
        overlap = 0.0
    held = positions[np.abs(positions) > 1e-12]
    direction_alignment = (abs(float(held.sum())) / float(np.abs(held).sum())
                           if len(held) else 0.0)
    return {
        "active_agents": int(np.count_nonzero(np.abs(orders) > 0)),
        "gross_order_flow": gross_order,
        "net_order_flow": net_order,
        "order_synchronization": abs(net_order) / gross_order if gross_order else 0.0,
        "position_directional_alignment": direction_alignment,
        "position_magnitude_overlap": overlap,
        "position_hhi": float(np.square(np.abs(positions) / gross_position).sum())
                        if gross_position else 0.0,
    }
