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
from pytest import approx

from viva_cpm_studies.dicty.camp_kinetics import (
    CampParams, excite_step, simulate_0d, simulate_1d)

P = CampParams.from_bands_yaml()

# Stimulus amplitudes: relay threshold c1 = a/(C1+C2) = 0.1/23 ~ 0.0043.
SUB = 0.002      # below c1 -> pure decay
SUPRA = 0.1      # above c2-independent threshold, fires reliably


def to_min(steps):
    return steps * P.s_per_step / 60.0


def count_peaks(c, level=0.5):
    up = (c[:-1] < level) & (c[1:] >= level)
    return int(up.sum())


def test_params_loaded_from_bands():
    assert (P.C1, P.C2, P.C3) == (20, 3, 15)
    assert P.a_relay == approx(0.1) and P.a_osc == approx(-0.1)
    assert P.dt == approx(0.01) and P.dx == approx(0.37)
    assert P.wave_speed == approx(200)
    assert (P.wave_period_min, P.wave_period_max) == (2, 3)


def test_excite_step_is_local_and_vectorised():
    c = np.array([0.0, 0.5, 1.0]); r = np.zeros(3)
    c2, r2 = excite_step(c, r, params=P, a=P.a_relay, dt=P.dt)
    assert c2.shape == (3,)
    # c=1.0 is in the c>c2 branch: f = C3*(c-1) = 0 -> c unchanged when r=0
    assert c2[2] == approx(1.0)
    # c=0 at rest: f=0, r=0 -> fixed point
    assert (c2[0], r2[0]) == (0.0, 0.0)


def test_subthreshold_decays():
    c = simulate_0d(SUB, params=P, a=P.a_relay, dt=P.dt, steps=5000)
    assert c.max() <= SUB + 1e-12
    assert c[-1] < 1e-6


def test_suprathreshold_single_spike_then_refractory():
    steps = 12000
    c = simulate_0d(SUPRA, params=P, a=P.a_relay, dt=P.dt, steps=steps)
    assert count_peaks(c) == 1
    assert abs(c[-1]) < 1e-3          # recovered to rest, no second spike
    r = simulate_0d(SUPRA, params=P, a=P.a_relay, dt=P.dt, steps=steps,
                    return_r=True)
    above = np.where(r > P.r_th)[0]
    dur_min = to_min(above[-1] - above[0])
    assert dur_min == approx(P.refractory_period, rel=P.refractory_rel)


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


def test_oscillator_period_in_published_range():
    c = simulate_0d(0.0, params=P, a=P.a_osc, dt=P.dt, steps=400000)
    up = np.where((c[:-1] < 0.5) & (c[1:] >= 0.5))[0]
    assert len(up) >= 3
    period = to_min(np.diff(up)[-1])
    assert P.wave_period_min <= period <= P.wave_period_max
