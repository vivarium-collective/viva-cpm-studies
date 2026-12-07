"""Provisional derivation of cAMP wave numbers from the published Pushchino-FHN
parameters (Maree & Hogeweg 2002, Fig. 1 caption). Task 2's oracle supersedes this.
Run: python -I workspace/references/derivations/camp_wave_derivation.py
Prints: oscillator period, relay-wave speed, refractory duration (r > r_th), physical D."""
import numpy as np

C1, C2, C3, E1, E2, E3, K, D = 20, 3, 15, 0.5, 0.0589, 0.5, 3.5, 1.0
DT, DX, R_TH = 0.01, 0.37, 0.2          # PDE steps, refractory gate
S_PER_STEP, UM_PER_GRID = 0.1, 5.0      # Maree 2002 scaling


def step(c, r, a, diffuse=True):
    f = np.where(c < a / (C1 + C2), C1 * c,
                 np.where(c <= (a + C3) / (C2 + C3), -C2 * c + a, C3 * (c - 1)))
    e = np.where(c < a / (C1 + C2), E1,
                 np.where(c <= (a + C3) / (C2 + C3), E2, E3))
    lap = 0.0
    if diffuse:
        p = np.pad(c, 1, mode="edge")
        lap = (p[2:] - 2 * p[1:-1] + p[:-2]) / DX**2
    return c + DT * (D * lap - f - r), r + DT * e * (K * c - r)


# oscillator (a = -0.1), no diffusion: period from 0.5 up-crossings
c, r, prev, cross = np.zeros(1), np.zeros(1), 0.0, []
for i in range(400000):
    c, r = step(c, r, -0.1, diffuse=False)
    if prev < 0.5 <= c[0]:
        cross.append(i)
    prev = c[0]
period_steps = float(np.diff(cross)[-1])

# excitable relay (a = 0.1), 1D wave launched from the left edge
c, r = np.zeros(800), np.zeros(800)
c[:10] = 1.0
hist = {s: [] for s in (300, 500)}
for _ in range(60000):
    c, r = step(c, r, 0.1)
    for s in hist:
        hist[s].append((c[s], r[s]))
first = lambda s: next(j for j, (cc, _) in enumerate(hist[s]) if cc > 0.5)
t1, t2 = first(300), first(500)
speed_grid_per_step = 200 / (t2 - t1)
rr = np.array(hist[500])[t2:, 1]
above = np.where(rr > R_TH)[0]
refr_steps = above[-1] - above[0]

print(f"oscillator period: {period_steps:.0f} steps = {period_steps*S_PER_STEP/60:.2f} min")
print(f"wave speed: {speed_grid_per_step:.4f} grid/step = "
      f"{speed_grid_per_step*UM_PER_GRID/S_PER_STEP*60:.0f} um/min")
print(f"refractory (r>{R_TH}): {refr_steps} steps = {refr_steps*S_PER_STEP:.0f} s = {refr_steps*S_PER_STEP/60:.2f} min")
print(f"physical D: {D*(UM_PER_GRID/DX)**2/(S_PER_STEP/DT):.1f} um^2/s")
