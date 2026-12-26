"""AQCM v2.0.0-dev configuration and validation."""
from dataclasses import dataclass

@dataclass(frozen=True)
class ModelConfig:
    n_agents: int = 100
    ai_accessibility: float = 0.5       # A: AI share among informed agents
    information_homogeneity: float = 0.5 # H: pairwise common-error correlation among AI agents
    competition: float = 0.5             # C: market participation intensity
    base_activity_rate: float = 0.25
    max_activity_rate: float = 1.0
    theta_ai: float = 0.30             # AI predictive advantage; 0=no advantage, 1=perfect forecast
    signal_sd: float = 0.10
    target_scale: float = 2.0
    adjustment_speed: float = 0.50
    risk_aversion: float = 1.0
    max_position: float = 5.0
    max_order: float = 2.0
    market_depth: float = 100.0
    permanent_impact: float = 0.02
    # Microstructure coefficients. Gross activity and directional imbalance
    # enter temporary execution concessions through separate channels.
    temporary_gross_impact: float = 0.025
    temporary_imbalance_impact: float = 0.015
    liquidity_resilience: float = 0.65
    half_spread: float = 0.0005
    execution_rate_cap: float = 0.10
    enable_permanent_impact: bool = True
    enable_temporary_impact: bool = True
    enable_common_ai_error: bool = True

    def validate(self):
        unit = ("ai_accessibility", "information_homogeneity", "competition",
                "base_activity_rate", "max_activity_rate", "theta_ai",
                "adjustment_speed", "liquidity_resilience")
        for name in unit:
            x = getattr(self, name)
            if not 0 <= x <= 1:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.n_agents < 2:
            raise ValueError("n_agents must be >= 2")
        if self.base_activity_rate > self.max_activity_rate:
            raise ValueError("base_activity_rate cannot exceed max_activity_rate")
        for name in ("signal_sd", "target_scale", "risk_aversion", "max_position",
                     "max_order", "market_depth"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive")
        if self.execution_rate_cap <= 0:
            raise ValueError("execution_rate_cap must be positive")
        for name in ("permanent_impact", "temporary_gross_impact",
                     "temporary_imbalance_impact", "half_spread"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} cannot be negative")
        return self
