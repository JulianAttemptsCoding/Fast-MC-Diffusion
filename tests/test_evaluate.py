import numpy as np
from zdc_fastmc.evaluate import (
    compare_1d, bootstrap_ci, classifier_two_sample_auc, acceptance_gates,
    transverse_moments, shower_start_layer, layer_correlation_matrix,
    occupancy_per_channel, occupancy_absolute_error,
)

def test_metrics():
    rng=np.random.default_rng(1); a=rng.normal(size=500); b=a.copy()
    r=compare_1d(a,b); assert abs(r.relative_mean_bias)<1e-12
    lo,hi=bootstrap_ci(a,b,n_boot=20); assert lo<=hi
    x=rng.normal(size=(300,4)); auc=classifier_two_sample_auc(x,x.copy()); assert .5<=auc<.65
    assert acceptance_gates({'x':{'relative_mean_bias':0,'relative_resolution_difference':0}},.5)['passed']


def _fake_shower(n=20, seed=0):
    rng = np.random.default_rng(seed)
    ecal = rng.random((n, 400)) * (rng.random((n, 400)) > 0.7)
    hcal = rng.random((n, 64, 100)) * (rng.random((n, 64, 100)) > 0.9)
    hcal[:, -1, 90:] = 0
    mask = np.ones((64, 100), dtype=bool); mask[-1, 90:] = False
    ecal_xy = rng.normal(size=(400, 2)) * 20
    hcal_xy = rng.normal(size=(64, 100, 2)) * 25
    return ecal, hcal, mask, ecal_xy, hcal_xy


def test_transverse_moments_shape_and_finite():
    ecal, hcal, mask, ecal_xy, hcal_xy = _fake_shower()
    m = transverse_moments(ecal, hcal, ecal_xy, hcal_xy, mask)
    assert m.shape == (20, 3)
    assert np.isfinite(m).all()
    assert (m[:, 1] >= 0).all()  # rms nonnegative


def test_shower_start_layer_bounds():
    ecal, hcal, mask, _, _ = _fake_shower()
    start = shower_start_layer(hcal, mask)
    assert start.shape == (20,)
    assert (start >= 0).all() and (start <= 64).all()


def test_shower_start_layer_detects_first_hit():
    hcal = np.zeros((3, 64, 100)); mask = np.ones((64, 100), dtype=bool)
    hcal[0, 5, 0] = 1.0  # event 0 starts at layer 5
    hcal[1, 0, 0] = 1.0  # event 1 starts at layer 0
    # event 2 has no energy -> should report 64 (past the end)
    start = shower_start_layer(hcal, mask)
    assert start[0] == 5 and start[1] == 0 and start[2] == 64


def test_layer_correlation_matrix_shape_and_symmetric():
    ecal, hcal, _, _, _ = _fake_shower(n=50)
    corr = layer_correlation_matrix(ecal, hcal)
    assert corr.shape == (65, 65)
    assert np.allclose(corr, corr.T, equal_nan=True)
    diag = np.diag(corr)
    assert np.allclose(diag[np.isfinite(diag)], 1.0)


def test_occupancy_and_absolute_error():
    ecal, hcal, mask, _, _ = _fake_shower(n=200)
    occ = occupancy_per_channel(ecal, hcal, mask)
    assert occ["ecal_occupancy"].shape == (400,)
    assert occ["hcal_occupancy"].shape == (64, 100)
    assert (occ["hcal_occupancy"][~mask] == 0).all()
    err = occupancy_absolute_error(ecal, ecal, hcal, hcal, mask)
    assert err["ecal_max_abs_error_above_threshold"] == 0.0
    assert err["hcal_max_abs_error_above_threshold"] == 0.0
