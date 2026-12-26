from aqcm_v2.homogeneity_sweep import run_homogeneity_sweep

def test_h_sweep_generates_expected_cells(tmp_path):
    out = run_homogeneity_sweep(repeats=1, periods=5, agents=12,
                                output=tmp_path)
    assert out["rows"] == 2 * 5 * 2 * 3
    assert (tmp_path / "h_sweep_summary.csv").exists()
