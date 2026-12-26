import numpy as np
from aqcm_v2.config import ModelConfig
from aqcm_v2.information import generate_forecasts
from aqcm_v2.competition import activity_probability, order_diagnostics
from aqcm_v2.agents import assign_ai_agents, desired_orders
from aqcm_v2.market_impact import update_market_impact
from aqcm_v2.experiment import factorial_design, design_matrix

def test_config_and_factorial_design():
    assert ModelConfig().validate()
    rows = factorial_design()
    assert len(rows) == 8
    assert np.linalg.matrix_rank(np.asarray(design_matrix(rows))) == 8

def test_homogeneity_changes_only_ai_error_dependence():
    n=100; ai=np.ones(n,dtype=bool); rng=np.random.default_rng(5)
    e0=[]; e1=[]
    for _ in range(500):
        e0.append(generate_forecasts(0,n,ai,0,1,0,rng)[1])
        e1.append(generate_forecasts(0,n,ai,1,1,0,rng)[1])
    e0=np.asarray(e0); e1=np.asarray(e1)
    assert abs(np.corrcoef(e0[:,0],e0[:,1])[0,1]) < .12
    assert np.corrcoef(e1[:,0],e1[:,1])[0,1] > .98

def test_competition_monotonically_changes_activity():
    assert activity_probability(0,.2,1)==.2
    assert activity_probability(1,.2,1)==1

def test_ai_accessibility_controls_group_assignment():
    rng=np.random.default_rng(1)
    u=np.linspace(0,1,100,endpoint=False)
    assert assign_ai_agents(100,0,rng,u).sum()==0
    assert assign_ai_agents(100,1,rng,u).sum()==100

def test_orders_respect_limits_and_inactive_agents_do_not_trade():
    f=np.array([1.,-1.,.5]); p=np.zeros(3); active=np.array([True,False,True])
    q=desired_orders(f,p,active,10,1,1,2,.5)
    assert np.max(np.abs(q)) <= .5
    assert q[1] == 0

def test_impact_separates_signed_permanent_and_transient_execution_channels():
    x=update_market_impact(2, 4, 10, .1, .2, .1, 0, .5)
    assert np.isclose(x["permanent_log_impact"], .02)
    assert np.isclose(x["temporary_pressure"], .10)
    assert np.isclose(x["temporary_state"], .10)
    y=update_market_impact(0, 0, 10, .1, .2, .1, x["temporary_state"], .5)
    assert np.isclose(y["temporary_state"], .05)

def test_diagnostics_distinguish_sync_overlap_and_concentration():
    d=order_diagnostics(np.array([1.,1.,-1.]),np.array([2.,1.,-1.]))
    assert d["order_synchronization"] != d["position_directional_alignment"]
    assert d["position_hhi"] > 0


def test_theta_ai_controls_ai_forecast_error_scale():
    n=100; ai=np.ones(n,dtype=bool); rng=np.random.default_rng(19)
    _, e_low = generate_forecasts(0,n,ai,0.0,1.0,0.0,rng,
                                  common_shock=0.0,idiosyncratic_shocks=np.ones(n))
    _, e_high = generate_forecasts(0,n,ai,0.0,1.0,0.6,rng,
                                   common_shock=0.0,idiosyncratic_shocks=np.ones(n))
    assert np.allclose(e_low,1.0)
    assert np.allclose(e_high,0.4)

def test_theta_ai_does_not_change_non_ai_forecasts():
    n=20; ai=np.zeros(n,dtype=bool); rng=np.random.default_rng(20)
    shocks=np.linspace(-1,1,n)
    _, e0=generate_forecasts(0,n,ai,0.8,0.1,0.0,rng,
                             common_shock=.5,idiosyncratic_shocks=shocks)
    _, e1=generate_forecasts(0,n,ai,0.8,0.1,0.9,rng,
                             common_shock=.5,idiosyncratic_shocks=shocks)
    assert np.array_equal(e0,e1)

def test_theta_ai_validation():
    import pytest
    with pytest.raises(ValueError):
        generate_forecasts(0,2,np.array([True,True]),0.5,1.0,1.1,np.random.default_rng(1))
