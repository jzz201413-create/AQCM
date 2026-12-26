"""Information production: AI predictive advantage and within-AI error homogeneity."""
import numpy as np

def generate_forecasts(expected_return, n_agents, ai_mask, homogeneity,
                       signal_sd, theta_ai, rng, common_shock=None,
                       idiosyncratic_shocks=None):
    """Generate noisy forecasts with explicit, separable A and H channels.

    A determines ai_mask outside this function. H controls pairwise correlation
    of AI forecast errors; it does not directly set holdings or order overlap.
    AI idiosyncratic error SD is signal_sd * (1 - theta_ai).
    """
    if not 0 <= homogeneity <= 1:
        raise ValueError("homogeneity must be in [0, 1]")
    ai_mask = np.asarray(ai_mask, dtype=bool)
    if ai_mask.shape != (n_agents,):
        raise ValueError("ai_mask must have shape (n_agents,)")
    if common_shock is None:
        common_shock = rng.normal()
    if idiosyncratic_shocks is None:
        idiosyncratic_shocks = rng.normal(size=n_agents)
    idiosyncratic_shocks = np.asarray(idiosyncratic_shocks, dtype=float)
    if idiosyncratic_shocks.shape != (n_agents,):
        raise ValueError("idiosyncratic_shocks must have shape (n_agents,)")

    errors = signal_sd * idiosyncratic_shocks
    if not 0 <= theta_ai <= 1:
        raise ValueError("theta_ai must be in [0, 1]")
    ai_error_ratio = 1.0 - theta_ai
    ai_errors = signal_sd * ai_error_ratio * (
        np.sqrt(homogeneity) * common_shock
        + np.sqrt(1.0 - homogeneity) * idiosyncratic_shocks[ai_mask]
    )
    errors[ai_mask] = ai_errors
    return expected_return + errors, errors
