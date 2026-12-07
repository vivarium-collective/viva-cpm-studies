"""Validate the cAMP excitable-kinetics oracle against the Task 1 bands.

Expected values come from workspace/references/dicty_bands.yaml via
CampParams.from_bands_yaml(); nothing is hardcoded except stimulus amplitudes
and step counts (documented below).

Unit conversion: 1 step = 0.1 s, 1 grid point = 5 um (bands `scaling`).
  speed [um/min] = (grid/step) * 5 um * (60 s/min / 0.1 s/step)
  time  [min]    = steps * 0.1 s / 60
One step = one explicit-Euler PDE solve (dimensionless dt_pde = 0.01) = 0.1 s,
exactly as in the derivation script; the model dt is dimensionless.
"""
import numpy as np
import pytest
import yaml
from pathlib import Path
from pytest import approx

from viva_cpm_studies.dicty.camp_kinetics import (
    CampParams, excite_step, simulate_0d, simulate_1d)

P = CampParams.from_bands_yaml()

# Stimulus amplitudes: relay threshold c1 = a/(C1+C2) = 0.1/23 ~ 0.0043.
SUB = 0.002      # below c1 -> pure decay
SUPRA = 0.1      # well above c1, fires reliably


def to_min(steps):
    return steps * P.s_per_step / 60.0


def count_peaks(c, level=0.5):
    up = (c[:-1] < level) & (c[1:] >= level)
    return int(up.sum())


def test_params_loaded_from_bands():
    y = yaml.safe_load((Path(__file__).resolve().parents[2]
                        / "workspace/references/dicty_bands.yaml").read_text())
    kp = y["kinetics"]["params"]
    for n in ("C1", "C2", "C3", "eps1", "eps2", "eps3", "k", "r_th"):
        assert getattr(P, n) == approx(kp[n]["value"])
    assert P.a_relay == approx(kp["a_excitable_relay"]["value"])
    assert P.a_osc == approx(kp["a_oscillatory"]["value"])
    assert P.dt == approx(kp["dt_pde"]["value"])
    assert P.dx == approx(kp["dx_pde"]["value"])
    assert P.D == approx(y["camp_diffusion_D"]["value"])
    assert P.wave_speed == approx(y["wave_speed"]["value"])
    assert P.wave_period_min == y["wave_period"]["value_min"]
    assert P.wave_period_max == y["wave_period"]["value_max"]
    assert P.refractory_period == approx(y["refractory_period"]["value"])
    for n in ("wave_speed_rel", "refractory_rel", "wave_period_rel"):
        assert getattr(P, n) == approx(y["tolerances"][n]["value"])
    # scaling parse sanity (guards regex mis-parse; values per bands text)
    assert 0.01 <= P.s_per_step <= 10 and 0.1 <= P.um_per_grid <= 100


def test_missing_custom_path_raises():
    with pytest.raises(FileNotFoundError):
        CampParams.from_bands_yaml("no/such/bands.yaml")


def test_excite_step_is_local_and_vectorised():
    c1 = P.a_relay / (P.C1 + P.C2)
    c2 = (P.a_relay + P.C3) / (P.C2 + P.C3)
    cm = 0.5 * (c1 + c2)                     # middle branch
    c = np.array([0.0, cm, 1.0]); r = np.array([0.0, 0.3, 0.0])
    c_new, r_new = excite_step(c, r, params=P, a=P.a_relay, dt=P.dt)
    assert c_new.shape == (3,)
    # c=0 at rest (below c1): f=C1*0=0, r=0 -> fixed point
    assert (c_new[0], r_new[0]) == (0.0, 0.0)
    # middle branch: f = -C2*c + a ; eps = eps2
    f = -P.C2 * cm + P.a_relay
    assert c_new[1] == approx(cm + P.dt * (-f - 0.3))
    assert r_new[1] == approx(0.3 + P.dt * P.eps2 * (P.k * cm - 0.3))
    # c=1.0 is in the c>c2 branch: f = C3*(c-1) = 0
    assert c_new[2] == approx(1.0)
    # locality: each element depends only on itself
    c_one, _ = excite_step(c[1:2], r[1:2], params=P, a=P.a_relay, dt=P.dt)
    assert c_one[0] == approx(c_new[1])


def test_subthreshold_decays():
    c = simulate_0d(SUB, params=P, a=P.a_relay, dt=P.dt, steps=5000)
    assert c.max() <= SUB + 1e-12
    assert c[-1] < 1e-6


def test_0d_single_spike_kinetics_sanity():
    steps = 12000
    c = simulate_0d(SUPRA, params=P, a=P.a_relay, dt=P.dt, steps=steps)
    assert count_peaks(c) == 1
    assert abs(c[-1]) < 1e-3          # recovered to rest, no second spike
    # NOTE: sanity check only. The refractory band (1.28 min) is defined behind
    # a propagating 1D wave and is validated by test_1d_refractory_behind_wave;
    # a well-mixed 0D point has no diffusive coupling (1.46 min), so this does
    # NOT validate the band -- only a loose recovery-time bound is asserted.
    r = simulate_0d(SUPRA, params=P, a=P.a_relay, dt=P.dt, steps=steps,
                    return_r=True)
    above = np.where(r > P.r_th)[0]
    dur_min = to_min(above[-1] - above[0])
    assert 0.5 * P.refractory_period < dur_min < 2.0 * P.refractory_period


def test_1d_traveling_wave_speed():
    n = 800
    init = np.zeros(n); init[:10] = 1.0
    frames = simulate_1d(init, params=P, a=P.a_relay, D=P.D, dx=P.dx,
                         dt=P.dt, steps=40000, stride=10)
    # first time the front (c>0.5) reaches probes at grid 300 and 500
    t = [int(np.argmax(frames[:, i] > 0.5)) * 10 for i in (300, 500)]
    assert t[1] > t[0] > 0
    grid_per_step = 200 / (t[1] - t[0])
    um_per_min = grid_per_step * P.um_per_grid * 60.0 / P.s_per_step
    assert um_per_min == approx(P.wave_speed, rel=P.wave_speed_rel)


def test_1d_refractory_behind_wave():
    n = 800
    init = np.zeros(n); init[:10] = 1.0
    stride = 10
    _, rf = simulate_1d(init, params=P, a=P.a_relay, D=P.D, dx=P.dx,
                        dt=P.dt, steps=60000, stride=stride, return_r=True)
    durs = []
    for probe in (300, 500):
        above = np.where(rf[:, probe] > P.r_th)[0]
        assert len(above) > 0
        durs.append(to_min((above[-1] - above[0]) * stride))
    for d in durs:
        assert d == approx(P.refractory_period, rel=P.refractory_rel)


def test_oscillator_period_in_published_range():
    c = simulate_0d(0.0, params=P, a=P.a_osc, dt=P.dt, steps=400000)
    up = np.where((c[:-1] < 0.5) & (c[1:] >= 0.5))[0]
    assert len(up) >= 3
    period = to_min(np.diff(up)[-1])
    assert P.wave_period_min <= period <= P.wave_period_max
