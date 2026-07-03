# Horizon Model — Complete SPARC Pipeline
## User Guide

*Reproduces all results and figures from:*
*"Tully-Fisher Solved: The Flat Velocity Encodes the Horizon Fraction in Light Units"*
*Thomason (2026)*

---

## Quick start

```bash
unzip hm_sparc_complete.zip
cd hm_sparc_complete
pip install numpy pandas matplotlib scipy
python run.py
```

Results appear in `outputs/` in about 5–10 seconds.

---

## What this pipeline produces

| File | Contents |
|------|----------|
| `outputs/results_rings.csv` | Per-ring predictions + residuals (3262 rows) |
| `outputs/results_galaxies.csv` | Per-galaxy summary statistics |
| `outputs/btfr_per_galaxy.csv` | BTFR quantities: f_h, v², v⁴, a₀ per galaxy |
| `outputs/btfr_stats.txt` | Numerical results for the paper |
| `outputs/fig1_btfr.png` | BTFR + v² = f_h identity (3 panels) |
| `outputs/fig2_light_units.png` | v⁴ vs f_h² + V_flat predicted vs observed |
| `outputs/fig3_rotcurves.png` | Best / median / worst rotation curves (3×3) |
| `outputs/fig4_overview.png` | Acceleration plane + model scorecard |

---

## The physics

### Axiom

```
d = c² / a
```

Every acceleration `a` corresponds to a causal (Rindler) horizon at
distance `d`. This is a consequence of special relativity, not a postulate.

### Local minimum acceleration

A disk galaxy is geometrically intermediate between a 3D point mass and a
2D infinite sheet. Each limit defines a Rindler horizon:

```
3D point mass:     a_3D = G M_bar / R_disk²       d_3D = R_disk / f_h
2D infinite sheet: a_2D = G M_bar / (2 R_disk²)   d_2D = 2 R_disk / f_h
```

The Horizon Model is a theory of ratios. The geometric mean — the correct
interpolation between two multiplicative extremes in a ratio-based framework
— gives:

```
d_gm  = √(d_3D × d_2D) = √2 × R_disk / f_h
a_min = c² / d_gm = G M_bar / (√2 × R_disk²)
```

**k = √2 is not fitted.** It falls from the disk geometry.

### Interpolation formula

```
g_eff = g_bar × √(1 + a_min / g_bar)      [McCulloch 2017, Eq. 8]
V_HM  = √(g_eff × r)
```

- When `g_bar >> a_min`: boost → 1, Newton recovered exactly
- When `g_bar << a_min`: `g_eff → √(g_bar × a_min)`, rotation curve flattens

### The Tully-Fisher identity

In the deep-QI limit (`g_bar << a_min`), the flat rotation velocity satisfies:

```
V_flat⁴ = G M_bar × a_min
```

Substituting `a_min = G M_bar / R_disk²` (k=1, 3D limit) and defining
`f_h = G M_bar / (c² R_disk)` (compactness ratio):

```
V_flat⁴ = c⁴ × f_h²
```

In Light units (c = 1):

```
v² = f_h        (approximate; r = 0.923 across SPARC)
v⁴ = f_h²      (exact with k=1; our k=√2 model gives v⁴ = f_h²/√2)
```

The V⁴ exponent arises because the compactness ratio is squared.
The normalization `a₀ = G M_bar / R_disk²` is the local surface gravity of
each galaxy — not a universal constant.

---

## The blind analysis design

The key architectural feature: **kinematic data is sequestered before
the model runs.**

```
INPUTS (photometric — from imaging):
  Vgas(r), Vdisk(r), Vbul(r)    ← SPARC mass models from 21cm + Spitzer
  L36, MHI, Rdisk                ← galaxy properties from photometry
  R                               ← ring radius (geometric)

SEQUESTERED (kinematic — written to validation/ and not read again):
  validation/kinematic_rings.csv     ← Vobs(r), e_Vobs  [primary target]
  validation/kinematic_galaxies.csv  ← Vflat            [secondary target]

DERIVED (computed from inputs only):
  f_gas, ml, Vbar, g_bar            ← baryonic chain
  r_h = GM/c², f_h = r_h/R_disk    ← Haug radius + compactness
  a_min = GM/(√2 R²)               ← local minimum acceleration
  V_HM = √(g_bar √(1+a_min/g_bar) r)  ← prediction
```

The model predicts V(r) at every ring without ever seeing Vobs or Vflat.
Step 4 opens `kinematic_rings.csv` for scoring. Step 5 opens
`kinematic_galaxies.csv` for the BTFR comparison.

---

## Results

### Rotation curves — 162 galaxies, 3262 rings

| Model | Mean \|res\| | Bias | ≤20% | Free params |
|-------|-------------|------|------|-------------|
| Newton (baryons only) | 45.52% | −44.04% | 10% | 0 |
| RAR (McGaugh+2016) | 16.10% | −3.99% | 75% | **1** |
| **HM (this work)** | **22.43%** | **−1.54%** | **53%** | **0** |
| HM vs Vflat (n=129) | 22.34% | +4.37% | — | 0 |

The −1.54% bias is the primary result: the model is correctly centred
with no free parameters and no fixed cosmic constant.

### Tully-Fisher — 129 galaxies with measured Vflat

| Relation | Slope | r | σ (dex) |
|----------|-------|---|---------|
| v² vs f_h | 0.705 | 0.923 | 0.178 |
| V_flat⁴ vs G×M_bar | 1.057 | 0.956 | 0.274 |

HM V_flat prediction (k=√2): |res| = 23.11%, bias = −0.55%

Per-galaxy a₀ = V_flat⁴/(GM): median 1.78×10⁻¹⁰ m/s²
(literature a₀ = 1.20×10⁻¹⁰ m/s², McGaugh+2016)

---

## File-by-file reference

### `physics.py`

All physical constants and formulas. Key functions:

- `gas_fraction(L36, MHI)` — baryonic gas fraction
- `ml_star(f_gas)` — M/L ratio at 3.6 µm
- `v_bar(Vgas, Vdisk, Vbul, ml)` — baryonic circular velocity
- `g_bar(Vbar, r_m)` — baryonic centripetal acceleration
- `local_amin(M_bar_kg, R_disk_m)` — **the model**: `GM/(√2 R²)`
- `hm_velocity(g_bar, r_m, a_min)` — **the prediction**: `√(g_eff × r)`
- `newton_velocity`, `rar_velocity` — comparison models

### `src/s0_parse.py`

Reads raw SPARC MRT files → clean CSVs. Handles the CDS/VizieR
byte-range column format. Uses `sparc_table1_clean.csv` as a
pre-parsed fallback for the galaxy properties table.

### `src/s1_sample.py`

Applies 162-galaxy sample cuts and sequesters kinematic data:
- Q > 2 removed (12 galaxies)
- CamB removed (Khelashvili+2023)
- PGC51017 removed (Li+2018)
- Vobs, e_Vobs → `validation/kinematic_rings.csv`
- Vflat → `validation/kinematic_galaxies.csv`

### `src/s2_derive.py`

Computes the full baryonic + compactness chain from photometric inputs:
`f_gas → ml → Vbar → g_bar` and `M_bar → r_h → f_h → a_min`.
Also stores `a_3D` and `a_2D` (the two limiting accelerations).

### `src/s3_predict.py`

Applies Newton, RAR, and HM formulas to each ring. No kinematic data.

### `src/s4_compare.py`

Opens `validation/kinematic_rings.csv` for the first time. Scores
ring-by-ring rotation curve predictions.

### `src/s5_btfr.py`

Opens `validation/kinematic_galaxies.csv`. Computes BTFR quantities
(v², v⁴, f_h, f_h², a₀) per galaxy. Tests the v² = f_h identity.
Tests the HM V_flat prediction from V_flat = (GM × a_min)^(1/4).

### `src/s6_plots.py`

Produces all four figures from the completed analysis data.

---

## Sample selection rationale

| Cut | N removed | Reason | Citation |
|-----|-----------|--------|----------|
| Q > 2 | 12 | Non-equilibrium rotation curves | Lelli+2016 |
| CamB | 1 | Peculiar kinematics | Khelashvili+2023 |
| PGC51017 | 1 | Starburst, not in equilibrium | Li+2018 |
| **Final sample** | **162** | | |

---

## Directory layout

```
hm_sparc_complete/
│
├── run.py              ← entry point: python run.py
├── physics.py          ← all constants and formulas
├── GUIDE.md            ← this document
│
├── src/
│   ├── s0_parse.py     ← MRT → CSV
│   ├── s1_sample.py    ← 162-galaxy filter + blind sequester
│   ├── s2_derive.py    ← g_bar, r_h, f_h, a_min from photometry
│   ├── s3_predict.py   ← V_HM, V_newton, V_rar (no kinematics)
│   ├── s4_compare.py   ← open blind, score rotation curves
│   ├── s5_btfr.py      ← BTFR + Tully-Fisher identity
│   └── s6_plots.py     ← all four publication figures
│
├── data/               ← raw SPARC input (read-only)
│   ├── MassModels_Lelli2016c_mrt.txt
│   ├── SPARC_Lelli2016c_mrt.txt
│   ├── BTFR_Lelli2019_mrt.txt
│   └── sparc_table1_clean.csv
│
├── validation/         ← SEQUESTERED (steps 0–4 do not read these)
│   ├── kinematic_rings.csv      ← Vobs, e_Vobs per ring
│   └── kinematic_galaxies.csv   ← Vflat per galaxy
│
└── outputs/            ← everything generated by run.py
    ├── fig1_btfr.png
    ├── fig2_light_units.png
    ├── fig3_rotcurves.png
    ├── fig4_overview.png
    ├── results_rings.csv
    ├── results_galaxies.csv
    ├── btfr_per_galaxy.csv
    └── btfr_stats.txt
```

---

## References

- Lelli, McGaugh & Schombert (2016), AJ 152:157 — SPARC database
- McGaugh, Lelli & Schombert (2016), PRL 117:201101 — RAR, a₀ = 1.20×10⁻¹⁰
- McCulloch (2017), arXiv:1709.04918 — Quantised Inertia, Eq. 8
- McCulloch (2012), Astro. Space Sci. 342:575 — V⁴ = GM × a_min (Eq. 9)
- Haug (2016), IJAA 6:206 — Haug gravitational radius r_h = GM/c²
- Khelashvili, Rudakovskyi & Iakubovskyi (2023), arXiv:1808.06140 — CamB
- Li, Lelli, McGaugh & Schombert (2018), A&A 615:A3 — PGC51017
