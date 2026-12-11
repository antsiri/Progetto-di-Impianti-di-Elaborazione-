"""
Regression tests on the real workbook: the analysis must reproduce the values
reported in the tables of the report (Regression chapter), within the
printed decimal places.
"""

import pytest

from regression.failure import failure_prediction

# (sheet, variable, R2, KSL D, Kendall tau)
OLS_KENDALL = [
    ('EXP2', 'nmail', 0.0200, 0.2956, -0.0242),
    ('EXP2', 'byte rec', 0.0126, 0.2411, -0.0316),
    ('EXP2', 'byte sent', 0.0341, 0.2422, -0.0392),
    ('os1', 'LIN1_VmSize', 0.8194, 0.0561, 0.8076),
    ('os3', 'LIN4_VmSize', 0.7774, 0.1336, 0.7832),
    ('os3', 'LIN4RSS', 0.6125, 0.1554, 0.5938),
    ('os3', 'LIN4_byte_letti__sec', 0.0001, 0.3172, -0.0506),
    ('os3', 'LIN4_byte_scritti__sec', 0.0000, 0.3111, -0.0171),
    ('VMres1', 'Allocated Heap', 0.0337, 0.0442, 0.0700),
    ('VMres2', 'Allocated Heap', 0.0248, 0.1004, 0.1378),
    ('VMres3', 'Allocated Heap', 0.0521, 0.0302, 0.2031),
]

# (sheet, variable, slope, CI low, CI high) of the Theil-Sen estimator
THEIL_SEN = [
    ('os1', 'LIN1_VmSize', 0.0316, 0.0307, 0.0323),
    ('VMres1', 'Allocated Heap', 0.691, 0.564, 0.818),
    ('VMres2', 'Allocated Heap', 0.671, 0.605, 0.737),
    ('VMres3', 'Allocated Heap', 2.903, 2.715, 3.092),
]

# (sheet, T_failure, T_min, T_max) in years
FAILURE = [
    ('VMres1', 49.0, 41.4, 60.0),
    ('VMres2', 50.5, 46.0, 56.0),
    ('VMres3', 11.7, 10.9, 12.5),
]


@pytest.mark.parametrize('sheet, y, r2, d, tau', OLS_KENDALL)
def test_ols_ksl_kendall(result, sheet, y, r2, d, tau):
    """R², Lilliefors D and Kendall tau as in the report tables."""
    r = result(sheet, y)
    assert r['R2'] == pytest.approx(r2, abs=5e-5)
    assert r['KSL_D'] == pytest.approx(d, abs=5e-5)
    assert r['kendall_tau'] == pytest.approx(tau, abs=5e-5)
    # Residuals are never normal in these datasets
    assert not r['normal_residuals']


def test_trend_decisions(result):
    """Trend detected or not as reported (p < 0.05)."""
    assert result('EXP2', 'nmail')['trend']
    assert not result('os3', 'LIN4_byte_scritti__sec')['trend']
    assert not result('EXP1', 'nmail')['trend']


@pytest.mark.parametrize('sheet, y, m, lo, hi', THEIL_SEN)
def test_theil_sen(result, sheet, y, m, lo, hi):
    """Theil-Sen slope and its 95% CI as in the report tables."""
    r = result(sheet, y)
    tol = 10 ** -(len(str(m).split('.')[1])) / 2
    assert r['ts_slope'] == pytest.approx(m, abs=tol)
    assert r['ts_ic_inf'] == pytest.approx(lo, abs=tol)
    assert r['ts_ic_sup'] == pytest.approx(hi, abs=tol)


@pytest.mark.parametrize('sheet, t, t_min, t_max', FAILURE)
def test_failure_prediction(result, sheet, t, t_min, t_max):
    """Heap saturation times (years) as in the report."""
    f = failure_prediction(result(sheet, 'Allocated Heap'))
    assert f['T_failure_years'] == pytest.approx(t, abs=0.05)
    assert f['T_min_years'] == pytest.approx(t_min, abs=0.05)
    assert f['T_max_years'] == pytest.approx(t_max, abs=0.05)


def test_trend_after_autocorrelation_correction(result):
    """With the AR(1) correction the EXP2 trends vanish, memory trends remain."""
    for y in ('nmail', 'byte rec', 'byte sent'):
        assert not result('EXP2', y)['trend_corr']
    assert not result('os2', 'LIN2_RSS')['trend_corr']
    for sheet in ('VMres1', 'VMres2', 'VMres3'):
        assert result(sheet, 'Allocated Heap')['trend_corr']
    assert result('os1', 'LIN1_VmSize')['trend_corr']
