# Dictyostelium cAMP kinetics: extracted equations, parameters, wave numbers

Machine-readable twin: `dicty_bands.yaml` (same directory). PDFs: `papers/`.
Papers (bib keys): `savill1997` (Savill & Hogeweg 1997, J Theor Biol 184:229), `maree1999` (Marée, Panfilov & Hogeweg 1999, Proc R Soc B 266:1351), `maree2001` (Marée & Hogeweg 2001, PNAS 98:3879), `maree2002` (Marée & Hogeweg 2002, Bull Math Biol 64:327).

Provenance tags: **published** = stated in the paper; **derived** = computed by us from the published equations, parameters and scaling (not a paper-stated number).

## excitable_eqns

Two-variable FitzHugh-Nagumo-type excitable medium with piecewise-linear "Pushchino kinetics" (Panfilov & Pertsov 1984; Panfilov & Winfree 1985), c = cAMP, r = refractoriness (Marée 2002, Eqs. 4-5; Marée 1999, Eq. 2; Savill 1997, Eq. 3):

```
dc/dt = D_c * lap(c) - f(c) - r
dr/dt = eps(c) * (k*c - r)
f(c)   = C1*c           (c < c1)
       = -C2*c + a      (c1 <= c <= c2)
       = C3*(c - 1)     (c > c2)
eps(c) = eps1 (c < c1), eps2 (c1 <= c <= c2), eps3 (c > c2)
c1 = a/(C1+C2),  c2 = (a+C3)/(C2+C3)
```
Outside signalling cells (stalk, pathfinder, slime sheath, medium): `dc/dt = D_c lap(c) - d_c (c - c0)` (Marée 2002, Eq. 6). Parameter `a` sets excitability: a > 0 excitable relay, a < 0 autonomous oscillator (limit cycle). Savill 1997 instead uses a parameter b (b = 0 excitable, b > 0 oscillatory) with a = 0.15.

## Parameter table

| Parameter | Value | Source |
|---|---|---|
| C1, C2, C3 | 20, 3, 15 | Marée 2002 Fig. 1 caption; Savill 1997 Fig. 1 caption; Marée 1999 Fig. 1 caption |
| eps1, eps2, eps3 | 0.5, 0.0589, 0.5 | same (o1,o2,o3 in Savill 1997) |
| k | 3.5 | same |
| a (excitable relay: PstO, Psp) | 0.1 | Marée 2002 Fig. 1 caption; Marée 1999 Eq. 3 text (Savill 1997: 0.15) |
| a (oscillatory: PstA / slug tip) | -0.1 | Marée 2002 Fig. 1 caption; Marée 1999 Eq. 3 text |
| D_c | 1 (dimensionless) | Marée 2002 Fig. 1 caption; Savill 1997 Fig. 1 caption |
| d_c, c0 (decay outside cells) | 0.05, -0.3 | Marée 2002 Fig. 1 caption |
| c_th, r_th (chemotaxis gate) | 0.05, 0.2 | Marée 2002 Sec. 2.3; Marée 1999 Sec. 2 |
| PDE time step, space step | 0.01, 0.37 (explicit Euler, central differences) | Marée 2002 Fig. 1; Marée 2001 Methods; Marée 1999 Fig. 1; Savill 1997 Fig. 1 |
| mu (chemotaxis strength) | 200 | Marée 2002 Fig. 1; Marée 2001 Table 1 footnote; Marée 1999 Fig. 1 (Savill 1997: 3) |
| NH3 modulation (2001, 1999 only) | a(tau,n) = a_tau + b_tau n^s/(1+(n/p)^s); PstA a=-0.20, PstO/Psp a=-0.025, b=0.0375/0.075, p=2, s=3, D_n=15 | Marée 2001 Methods (1999 uses a different form, Eq. 3) |

## camp_diffusion_D

Dimensionless D_c = 1 in all four papers (Marée 2002 Fig. 1; Savill 1997 Fig. 1). **No paper states a physical diffusion constant.** Under the published scaling (5 um per grid point, 0.1 s per step, dx = 0.37, dt = 0.01) this corresponds to about 18 um^2/s (derived), much lower than measured cAMP diffusion; the scaling is chosen to match wave speed and period, not D. NH3 diffuses faster, D_n = 15 (Marée 1999 Fig. 1; Marée 2001).

## wave_speed

Published target: about 200 um/min (Marée 2002 Sec. 3, citing Siegert & Weijer 1989), obtained by setting one grid point = 5 um. Derived check (1D simulation of the Fig. 1 relay medium, a = 0.1): 0.0654 grid points per step, which is 196 um/min at 5 um / 0.1 s. The published scaling is therefore self-consistent with the equations.

## wave_period

Published: 2-3 min, characteristic slug-stage periodicity (Marée 2002 Sec. 3, citing Siegert & Weijer 1992), set by 0.1 s per time step. Derived check: isolated oscillator, a = -0.1, period 13.53 dimensionless time units = 1353 steps = 2.26 min at 0.1 s/step. Savill 1997 (0.3 s per step, aggregation stage) reports 7 waves in 50 min, about 7.1 min per wave (Fig. 1 caption); our derived oscillator period at 0.3 s/step is about 6.8 min.

## refractory_period

**Not stated numerically in any of the four papers.** Marée 2002 Fig. 2 caption defines the refractory region qualitatively (c < c_th and r > r_th). Derived: at a point in the relay medium, r > r_th = 0.2 for about 766 steps after the wavefront passes, about 77 s (1.28 min) at 0.1 s/step; peak r about 2.34. Savill 1997 uses a fixed 50-step movement phase after c passes 0.1 and a stationary refractory phase otherwise (Sec. 2, text after Eq. 4).

## chemotaxis_form

Chemotaxis is a bias on the CPM copy attempt, up the local cAMP gradient: `dH' = dH - mu * (c_automaton - c_neighbor)` (Marée 2002 Sec. 2.3; Marée 2001 Methods; Marée 1999 Sec. 2; Savill 1997 Eq. 4). It is active only when c > c_th (0.05) and r < r_th (0.2), so cells move only on the rising wavefront and are inert in the wave back and refractory phase. Stalk, pathfinder and slime-sheath types neither signal nor respond. Strength mu = 200 in the three Marée papers (Savill 1997: mu = 3, its own energy units).

## Scaling

| Paper | CPM time step | Grid point | Notes |
|---|---|---|---|
| Marée 2002 / 1999 / 2001 | 0.1 s (one PDE solve) | 5 um | 2D |
| Savill 1997 | about 0.3 s (Fig. 1 caption) | about 8 "mm3" per grid point, as printed in the Fig. 1 caption (likely um^3, unverified); 3D | one PDE solve per step |

## Other CPM values seen (not needed for cAMP, recorded for later tasks)

Marée 2002 Fig. 1: T = 6, lambda = 1, H_diss = 0.8, H_diss(tube) = 30, V = 30 for cells; Table 1 gives the J matrix. Marée 1999 Fig. 1: T = 2, V = 30, lambda = 0.6. Savill 1997: V = 68, J values in Fig. 1 caption.

## Reproducing the derived values

`python -I workspace/references/derivations/camp_wave_derivation.py` prints the oscillator period, wave speed, refractory duration and physical D cited above. It is a provisional check; Task 2's oracle supersedes it.

## Caveats

- The refractory period and physical D are derived or unspecified, as flagged above. Tolerances in `dicty_bands.yaml` (20% relative) are our defaults, each labelled as such; the papers give a range only for wave period (2-3 min), which the gate uses directly (`value_min`/`value_max`).
- Text was extracted from PDFs with pdftotext; Greek symbols in Marée 1999 were garbled by the OCR layer (mu, lambda, eps) and were read from context and cross-checked against the 2001/2002 papers.
