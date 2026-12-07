# Savill & Hogeweg 1997: figure-match targets

Source: Savill NJ, Hogeweg P. "Modelling morphogenesis: from single cells to crawling slugs." J Theor Biol 184(3):229-235 (1997). PDF: `papers/savill-hogeweg-1997.pdf` (page 1 is a repository cover sheet; paper pp. 229-235 = PDF pages 2-8). Companion: `dicty-cAMP-kinetics.md`, `dicty_bands.yaml`.

Provenance tags used below: **[stated]** = printed in the paper text/caption; **[graph-read]** = read by eye off a plotted figure (approximate, +/- a plot-line width; the paper prints no table); **[derived]** = our arithmetic from stated values, NOT the paper's claim.

**Scope fact that shapes everything:** the model is 3D (abstract: "three-dimensional hybrid cellular automata/PDE model"; Fig 1 field 150x150x100). The only 2D-style view is Fig 2, which is an overhead view of the same 3D model on a 300x300 grid (not a separate 2D model). Figs 1, 2, 3, 4, 5 are all 3D simulations. The paper reports NO slug speed, NO slug dimensions/aspect ratio, NO cell-sorting index, NO wave speed. It reports no error bars or seed counts except "each point averaged over 10 simulations" (Fig 4).

## Common model config (Fig 1 caption, p.231 facing; Sec 2, pp.230-231). All "Fig 1 params" below mean this block.

| Item | Value | Citation |
|---|---|---|
| Lattice | 150 x 150 x 100 (Fig 2: 300 x 300 grid, xy extent) | Fig 1 caption; Fig 2 caption |
| Cells | 832 total: 4 autocycling (centre), 20% prestalk, 80% prespore; initial 4x4x4 automata cube each, round up by energy minimisation | Fig 1 caption |
| Initial density | 59% coverage = 9 x 10^5 amoebae/cm^2 | Fig 1 caption |
| Types | tau in {a (autocycling prestalk), k (prestalk), p (prespore)}; assigned randomly, ratio 1 prestalk : 4 prespore, "just before aggregation" | Sec 2 p.230; Sec 3 p.231 |
| Hamiltonian | H = sum J/2 (cell-cell) + sum J (cell-medium) + lambda (v-V)^2; lambda value NOT stated in paper | Eq 1, p.230 |
| Target volume V | 68 (mean actual volume ~60) | Fig 1 caption; p.230 |
| Copy rule | p=1 if dH < -0.1, else exp(-(dH+0.1)); the -0.1 offset stops sorting in non-movement phase; no explicit temperature symbol (T=1 implicit) | Eq 2, p.230 |
| Bond energies J | see "Open decisions" #1: the caption's J list is partly ambiguous in the PDF image | Fig 1 caption |
| Chemotaxis | dH' = dH - mu (c_automaton - c_neighbour), mu = 3, applied only in the 50-step movement phase | Eq 4, p.231; Fig 1 caption |
| cAMP PDE | Panfilov-Winfree excitable (FitzHugh-Nagumo-type), eqn 3; a=0.15 (excitable, b=0); autocycling cells b>0 (value NOT stated); C1=20 C2=3 C3=15, c1=0.0065 c2=0.841, D=1, eps1=0.5 eps2=0.0589 eps3=0.5, k=3.5; explicit Euler dt=0.01, dx=0.37, central difference | Eq 3 p.230; Fig 1 caption |
| Scaling | 1 step (one PDE solve) ~ 0.3 s; 1 grid point ~ 8 "um^3" as printed; one automaton swap attempt per automaton per step | Fig 1 caption |
| Movement phase | 50 time steps after local c passes 0.1; otherwise stationary/refractory | p.231 |
| Gravity (slug onset) | 45 degree bias on copy probability, applied "after 25 waves" | p.231 (Sec 2 end, Sec 3) |
| No parameter change | Same parameters through whole aggregation -> slug sequence | Abstract; Sec 7 p.233 |

---

## HEADLINE targets (what a reader checks the reproduction against)

### H1. Full developmental sequence with time-stamped stages (3D)
- **Observable:** Ordered morphological stages of one run: random monolayer -> streams + beginning mound -> most amoebae in mound -> fully formed (tall) mound -> mound almost fallen -> migrating slug.
- **Reported:** (a) t=0 random layer; (b) 50 min (7 waves): mound started, streams established; (c) 100 min (14 waves): most amoebae in mound; (d) 150 min (21 waves): mound fully formed; (e) 200 min (28 waves): mound almost fallen to ground; (f) 350 min (50 waves): slug migrating. **[stated]**
- **Citation:** Fig 1(a)-(f) caption; Sec 3 p.231.
- **Config:** Fig 1 params; Fig 1 shows 3D renders (3D).
- **Reproducibility:** Qualitative with time anchors. Stage order is a hard requirement; the time anchors are a loose band (single run shown, no variance). Time conversion depends on the unspecified wave source (see Open decision #4).

### H2. Prestalk-to-anterior cell sorting time course (Fig 5)
- **Observable:** % of prestalk cells located in the anterior end of mound/slug, relative to prestalk cells still in the prespore region, vs time.
- **Reported (all [graph-read], approximate):** ~2% at ~60 min; ~6-7% plateau across ~100-190 min (mound phase, flat segment); ~10% at ~200 min (labelled "Start of slug phase"); ~19% at ~250; ~31% at ~300; ~38-39% at ~350 min. Monotone rising, steepest after slug phase starts. Annotation "End of mound phase" at ~190 min. Caption calls it "a rough percentage".
- **Citation:** Fig 5, p.233; text Sec 5 p.233 ("pattern formation... via cell sorting due to differential adhesion only").
- **Config:** Fig 1 params (same run as Fig 1; the paper does not say otherwise); 3D.
- **Reproducibility:** Directional claim is firm (prestalk fraction in anterior increases monotonically and ends well above its starting value). The numeric points are graph-read from a "rough" plot and the paper does not define "anterior end" (see Open decision #3). Treat as a band with generous tolerance (e.g. endpoint in the tens of percent, not ~100%); a tight number test would be over-claiming. Note the endpoint is only ~38%, i.e. sorting is partial in the paper's own result.

### H3. Group vs single-amoeba velocity as function of cell-medium bond energy (Fig 4)
- **Observable:** Mean velocity (um/min) of a 16-cell prespore group and of a single prespore amoeba, vs J_{a,M} (the cell-medium bond energy) from 2 to 7; each point averaged over 10 simulations.
- **Reported ([graph-read], um/min):**

  | J_{a,M} | 2.0 | 3.0 | 4.0 | 5.0 | 6.0 | 7.0 |
  |---|---|---|---|---|---|---|
  | Group | ~3.1 | ~2.1 | ~1.3 | ~0.85 | ~0.8 | ~0.7 |
  | Single | ~0.8 | ~0.5 | ~0.3 | ~0.2 | ~0.15 | ~0.15 |

  Both decrease monotonically with J_{a,M}; group > single at every J_{a,M} (ratio about 4x at J=2, about 4-5x at J=7 [derived from graph-read]).
- **Citation:** Fig 4, p.232; text p.232 ("if amoebae adhere they will move faster than if they remain separated").
- **Config:** Fig 3 setup: plane, 16 amoebae + 1 individual at one end, cAMP plane-wave pulses of fixed period from the opposite end; "all parameters as in Fig 1 legend" other than J_{a,M} sweep; prespore amoebae; 3D. Wave period of the imposed pulses, plane size, and the 16-cell group shape/size beyond "16 amoebae" are NOT stated.
- **Reproducibility:** Hard quantitative in form (a curve with units) but values are graph-read and the experimental geometry/wave period is under-specified, so absolute velocities are only reproducible to the extent we choose the open settings. The ordering (group > single at all J) and the monotone decline are robust, directional claims. Absolute um/min also depends on the lattice-to-um and step-to-s scaling (Open decision #5).

### H4. Aggregation cAMP wave count vs time (wave period ~7.1 min)
- **Observable:** Number of cAMP waves elapsed vs simulated time.
- **Reported:** 7 waves at 50 min, 14 at 100, 21 at 150, 28 at 200, 50 at 350 min **[stated]** (Fig 1 caption). Implied constant period ~7.1 min per wave (350/50 = 7.0; 50/7 = 7.14) **[derived]**. Gravity switched on "after 25 waves" (p.231) **[stated]**, i.e. ~175-178 min **[derived]**, consistent with the mound falling between the 150 and 200 min panels.
- **Citation:** Fig 1 caption; Sec 3 p.231.
- **Config:** Eq 3 + Fig 1 PDE params; 0.3 s/step scaling. 3D field.
- **Reproducibility:** Hard quantitative (a number with a tolerance) BUT it conflates the cAMP oscillator period with the CPM-step scaling. Equivalent in steps **[derived]**: 7.1 min at 0.3 s/step ~ 1420 steps/wave; 350 min ~ 70,000 steps. The paper does not state the autocycling parameter b, so the period it produces cannot be checked from the paper alone (Open decision #2). Already encoded in `dicty_bands.yaml` (savill1997_aggregation 7.1 min, 0.3 s/step).

### H5. Qualitative morphogenesis checks: stream formation, mound, fall, crawl (Figs 1, 2)
- **Observable:** (i) Aggregation streams converge radially toward centres (Fig 2, overhead view, 300x300 grid); (ii) autocycling cells are pushed upward by incoming amoebae, building a growing mound (p.231); (iii) mound topples when the 45 degree downward bias is applied; (iv) the resulting slug crawls on the ground (Fig 1e-f); (v) slug is elongated, prestalk (yellow) cells at the front/anterior (Fig 1f).
- **Citation:** Fig 1, Fig 2, Sec 3 p.231, Sec 4 p.231, Sec 6 p.233.
- **Config:** Fig 1 params; Fig 2 uses a 300x300 xy grid with same parameters (z extent and cell count NOT stated for Fig 2); 3D.
- **Reproducibility:** Qualitative/shape claims; no numbers. Defensible tests are ordinal (streams exist; a single connected dense mound exists; mound height then decays; slug centre of mass translates). No threshold values come from the paper.

---

## SECONDARY targets

| # | Observable | Reported value/direction | Citation | Config dependency | Dim. | Reproducibility |
|---|---|---|---|---|---|---|
| S1 | Initial condition: cell count and composition | 832 cells; 4 autocycling in centre; 20% prestalk / 80% prespore; 59% coverage = 9x10^5 /cm^2 **[stated]**. Check **[derived]**: 150x150 grid at 8 um^3/point implies a 2 um grid edge if cubic, field = 300 um x 300 um = 9x10^-4 cm^2, x 9x10^5 = 810 cells, consistent with 832 to ~3%. | Fig 1 caption | Fig 1 params | 3D | Hard (exact counts); it is a setup check, not a result. The 4:1 ratio is stated as "approximately" (Sec 1: "approximately one fifth prestalk and four fifths prespore"). |
| S2 | Cell volume conservation | Target V=68; "average cell volume of ~60 in the simulations implies only a 1.6% change in the volume for a single automaton copying step" **[stated]** (1/60 = 1.67% [derived check]) | Sec 2 p.230 | lambda NOT stated | 3D | Hard-ish number (mean volume ~60), but depends on the unstated lambda and J; a test could assert mean volume in a band around 60 and below V=68. |
| S3 | Group of amoebae outpaces a lone amoeba in a plane-wave experiment (Fig 3) | 16-cell group has moved "a further distance" than the single cell after 7 cAMP waves **[stated]**, distance not given | Fig 3, p.232 | prespore cells; 7 waves; Fig 1 params; plane wave of fixed period | 3D | Qualitative/directional (it is the endpoint of the Fig 4 sweep at the J_{a,M} used in Fig 1, which is 3). |
| S4 | Mound topples near the gravity-on time | Gravity bias applied after 25 waves **[stated]**; Fig 1 shows mound "almost fallen" at 200 min, fully formed at 150 min | p.231; Fig 1 caption | 45 degree bias, dH' = dH + (z_auto - z_nbr) + (y_auto - y_nbr) | 3D | Semi-quantitative (25 waves ~177 min [derived]); fall is a bias that the authors added by hand, so it tests the implementation, not emergence. |
| S5 | Sorting is produced by differential adhesion alone and is robust to when types are assigned | Same sorting is observed when cell types are assigned only after the mound has partially formed **[stated]** | Sec 3 p.231 | J_{a,p}, J_{k,p} etc. (J values) | 3D | Qualitative; the paper shows no figure for this variant, so it is checkable only as a stated claim, not matched to a plot. |
| S6 | Swap vs copy dynamics give no change in results | "We observe no change in the results" when swapping instead of copying | Sec 2 p.230 | Eq 2 | 3D | Qualitative; no data shown. Low priority. |
| S7 | Streams form even though there is no cAMP-dependent density effect; stream-adhesion speed advantage | Within streams, adhesion speed effect on migration is "much weaker" than the effect of adhesion on group speed (so streams are proposed as a way to use adhesiveness to aggregate faster) | Sec 4 p.232 | Fig 4 setup | 3D | Qualitative/interpretive; no numbers. |
| S8 | cAMP wave direction in the slug and who moves | cAMP pulse initiated anterior; autocycling cells see no positive gradient and do not move; prestalk behind them move forward and push them; wave propagates backward causing all amoebae to move forward in small steps | Sec 6 p.233 | Eq 3-4; phase rules p.231 | 3D | Qualitative mechanism; testable as: anterior-to-posterior wave propagation along slug axis; net forward slug displacement. No speed given. |
| S9 | Gravity role in mound fall | Mound development is "not affected by turning the petri dish upside down" (experimental statement); model does not include gravity until topple | Sec 3 p.231 | n/a | n/a | Not a model output; cites experiments. Do not make it a test. |
| S10 | Prediction: cells in aggregates move faster than alone (evolutionary rationale) | Statement of prediction, supported by Fig 4 | Sec 7 p.234 | Fig 4 | 3D | Same as H3 ordering. Do not double-count. |
| S11 | Prediction: tip removal regenerates prestalk/prespore zones | "We could expect" regeneration; NOT simulated | Sec 5 p.233 | n/a | n/a | Not reproducible: no simulation or data. Exclude from acceptance tests. |
| S12 | Prediction: in strains without scroll waves all amoebae move at the same average speed and direction as the slug | Prediction only, not simulated | Sec 7 p.234 | n/a | n/a | Not reproducible: exclude. |

---

## Counts (for the study's test inventory)

- Total candidate targets: 17 (5 headline H1-H5, 12 secondary S1-S12). Of these, S10 duplicates H3, and S9, S11, S12 are not testable model outputs, so **13 distinct, testable targets**.
- **Hard quantitative (a number with a tolerance): 6** — H2 (Fig 5 curve, graph-read), H3 (Fig 4 curves, graph-read), H4 (wave count vs time), S1 (cell count/composition), S2 (volume ~60), S4 (fall after 25 waves ~177 min, semi-quantitative).
- **Qualitative/directional: 7 testable** (H1, H5, S3, S5, S6, S7, S8) plus 4 not testable (S9, S10 dup, S11, S12).
- Note: three of the six "hard" ones (H2, H3, plus H4's period) rely on values read from a plot or derived from caption arithmetic, not printed numbers. The only printed numbers are in the Fig 1 caption and text (S1, S2, H4 wave counts, config).

## Modeling decisions the paper leaves open (do not invent; choose and record each)

1. **Bond energies J.** The Fig 1 caption lists J for pairs among {a, k, p, M}; the printed list is partly ambiguous in the PDF image (J_{a,a}, J_{a,k}, J_{p,p}, J_{a,M}, J_{k,M}, J_{p,M} and a block of "=4" values for the heterotypic pairs). Verify against the typeset PDF (zoom, or the Utrecht repository copy `dspace.library.uu.nl/handle/1874/1405`) before locking. The text states only the principle: J_{tau,tau'} > 0 and gamma = J_{t1,M} + J_{t2,M} - J_{t1,t2}; homotypic adhesion stronger than heterotypic so prestalk and prespore sort (Sec 2 p.230).
2. **Autocycling parameter b** (eqn 3, "b>0 gives a stable limit cycle") is never given a numeric value, and the paper uses a (0.15) for excitability. The oscillator period it produces, and hence the 7.1 min wave period, cannot be verified from the paper. Also unstated: how the first wave is initiated beyond "four autocycling prestalk amoebae in the centre".
3. **Definition of "anterior end"** for the Fig 5 metric, and the denominator ("compared to prestalk cells still in the prespore region"), are not defined; it is also unclear how time is binned.
4. **Wave period to MCS mapping** at the aggregation stage: how many CPM steps per wave, given 0.3 s/step and a dimensionless PDE with dt=0.01 per solve (one PDE solve per step is stated; the dt=0.01 explicit Euler is 0.01 in dimensionless time per step). This is a derived consistency check rather than a paper-stated figure.
5. **Length/time scaling.** The caption says "one grid point to about 8 mm^3" (as printed; almost certainly um^3, unverified in the typeset text), so linear grid edge ~2 um is DERIVED (cube root of 8). Cell volume 68 voxels x 8 um^3 ~ 544 um^3 **[derived]**. Fig 4 velocity in um/min depends on this. Note `dicty-cAMP-kinetics.md` quotes 5 um/grid for the Marée papers; do not mix the two.
6. **lambda (volume stiffness)**, and temperature (implicit T=1 in Eq 2): lambda is not given in the text or caption.
7. **Chemotaxis phase details:** how "any site concentration passes 0.1" is evaluated across all sites of a cell; initial phase of each cell; whether cAMP is secreted per automaton site (the PDE is on the lattice with one point per automaton, and non-cell/air sites diffuse only).
8. **Boundary conditions** beyond "zero-flux at the ground layer and a single layer of lattice points around the amoeba-air boundary" (p.231); x-y boundaries are not stated.
9. **Fig 3/4 geometry:** plane size, group shape (16 cells as a block), wave period of imposed plane wave, distance/time measure of "velocity", whether the cAMP wave is imposed or generated.
10. **Slug-stage observables the paper never gives:** speed, length, width, aspect ratio, anterior/posterior composition, persistence time. Any acceptance test on these has no paper-derived band; they would have to be study-defined (and labelled so), not attributed to Savill 1997.
11. **Seeds/replicates:** Fig 1, 2, 5 appear to be single runs; only Fig 4 is averaged (10 simulations). No variance is reported, so any tolerance is a modeling decision.
12. **Fig 2 setup:** only "300x300 grid, same parameters"; z extent and cell count not given.
13. **Gravity mechanism:** the dH' term (z and y differences) is stated, but when exactly it is switched on is "after 25 waves"/"when the time comes", and its scale relative to mu is not discussed.

## Reproducibility risk summary

Biggest risk: the paper gives no slug-phase numbers and only graph-readable quantities (Figs 4, 5) with partly unspecified geometry and an ambiguous J list in the caption, so most "hard" bands would be our own readings rather than published values. Keep the graph-read points flagged as such in the pre-registration and use directional/ordinal tests for sorting and migration.
