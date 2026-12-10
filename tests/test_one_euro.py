import numpy as np

from app.core.one_euro import OneEuroFilter


def test_first_sample_passthrough():
    f = OneEuroFilter()
    assert np.allclose(f([1.0, 2.0], 0.0), [1.0, 2.0])


def test_constant_signal_stays_constant():
    f = OneEuroFilter()
    for i in range(30):
        out = f(np.array([5.0, -3.0]), i / 30)
    assert np.allclose(out, [5.0, -3.0])


def test_reduces_jitter():
    rng = np.random.default_rng(0)
    f = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    noisy = 100 + rng.normal(0, 3, 300)
    out = np.array([f(v, i / 30) for i, v in enumerate(noisy)]).ravel()
    assert np.std(out[50:]) < np.std(noisy[50:]) * 0.5


def test_beta_reduces_lag_on_fast_motion():
    t = np.arange(60) / 30
    signal = 600 * t  # fast linear motion, px
    slow = OneEuroFilter(min_cutoff=1.0, beta=0.0)
    fast = OneEuroFilter(min_cutoff=1.0, beta=0.05)
    lag_slow = signal[-1] - [slow(v, ti) for v, ti in zip(signal, t)][-1]
    lag_fast = signal[-1] - [fast(v, ti) for v, ti in zip(signal, t)][-1]
    assert lag_fast < lag_slow


def test_non_increasing_time_returns_previous():
    f = OneEuroFilter()
    f(1.0, 1.0)
    assert float(f(50.0, 1.0)) == 1.0


def test_reset():
    f = OneEuroFilter()
    f(1.0, 0.0)
    f.reset()
    assert float(f(9.0, 0.1)) == 9.0
