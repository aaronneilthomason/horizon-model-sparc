"""
s5_btfr.py — Baryonic Tully-Fisher Relation and Light Units Identity.

This step opens the sequestered Vflat values (kinematic_galaxies.csv)
and runs the Tully-Fisher / BTFR analysis described in the paper:

    "Tully-Fisher Solved: The Flat Velocity Encodes the Horizon
     Fraction in Light Units"

THE CORE IDENTITY (derived in the paper § 2):

  In Light units (c = 1), the flat rotation velocity satisfies:

      v²  = f_h        (approximate; exact in deep-QI limit with k=1)
      v⁴  = f_h²       (exact with k=1; with k=√2: v⁴ = f_h²/√2)

  where:
      v   = V_flat / c          (dimensionless velocity)
      f_h = GM_bar / (c²R_disk) (Haug radius / disk scale — compactness)

  Derivation route (not the Kepler assumption):
    1. Deep-QI limit:  V_flat² = √(GM × a_min)
    2. With a_min = GM/R_disk²:  V_flat⁴ = G²M²/R_disk² = c⁴×f_h²
    3. In Light units:  v⁴ = f_h²,  v² = f_h

  With k=√2 (geometric mean, our rotation curve model):
      v⁴ = f_h²/√2,  v² ≈ 0.84 × f_h  (approximate)

WHAT THIS STEP PRODUCES:
  outputs/btfr_per_galaxy.csv  — per-galaxy BTFR quantities
  outputs/btfr_stats.txt       — numerical results for the paper

NOTE ON BLINDING:
  This step reads validation/kinematic_galaxies.csv (Vflat).
  It is appropriate to open Vflat here because:
  - The rotation curve predictions (steps 2-4) are already complete
  - Vflat is an independent check on the BTFR identity, not the
    rotation curve fit itself
"""

import pathlib
import numpy as np
import pandas as pd
from scipy.stats import pearsonr, linregress

import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from physics import G, C, MSUN, KPC


def run(gbar_csv, validation_dir, output_dir):
    output_dir     = pathlib.Path(output_dir)
    validation_dir = pathlib.Path(validation_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("  Step 5 — Baryonic Tully-Fisher / Light units identity")
    print("           v² = f_h  (v⁴ = f_h²)  — opening Vflat")

    # ── Load per-galaxy photometric quantities ────────────────────────────
    gbar = pd.read_csv(gbar_csv)
    gbar['name'] = gbar['name'].astype(str).str.strip()

    per_gal = gbar.groupby('name').agg(
        M_bar_kg   = ('M_bar_kg',    'first'),
        Rdisk_m    = ('Rdisk_m',     'first'),
        r_h        = ('r_h',         'first'),
        f_h        = ('f_h',         'first'),
        a_min      = ('a_min_local', 'first'),
        a_3D       = ('a_3D',        'first'),
        a_2D       = ('a_2D',        'first'),
        T          = ('T',           'first'),
        f_gas      = ('f_gas',       'first'),
    ).reset_index()

    # ── Open the Vflat blind ──────────────────────────────────────────────
    kg = pd.read_csv(validation_dir / 'kinematic_galaxies.csv')
    kg['name'] = kg['name'].astype(str).str.strip()

    df = per_gal.merge(kg[['name','Vflat']], on='name', how='inner')
    df = df[df['Vflat'] > 0].copy()

    n = len(df)
    print(f"    Galaxies with measured Vflat: {n}")

    # ── Derived BTFR quantities ───────────────────────────────────────────
    df['Vflat_ms'] = df['Vflat'] * 1e3               # m/s
    df['v']        = df['Vflat_ms'] / C               # dimensionless
    df['v2']       = df['v']**2                        # v²
    df['v4']       = df['v']**4                        # v⁴
    df['f_h2']     = df['f_h']**2                      # f_h²
    df['GM']       = G * df['M_bar_kg']               # m³/s²
    df['Vf4_SI']   = df['Vflat_ms']**4                # m⁴/s⁴

    # Observed per-galaxy a₀ = V_flat⁴ / (G × M_bar)
    df['a0_obs']   = df['Vf4_SI'] / df['GM']

    # HM predicted V_flat from deep-QI: V_flat = (GM × a_min)^(1/4)
    df['Vflat_pred_sqrt2'] = (df['GM'] * df['a_min'])**0.25 / 1e3  # km/s  (k=√2)
    df['Vflat_pred_k1']    = (df['GM'] * df['a_3D'])**0.25 / 1e3   # km/s  (k=1, exact)

    # Residuals on Vflat prediction
    df['res_sqrt2'] = (df['Vflat_pred_sqrt2'] - df['Vflat']) / df['Vflat'] * 100
    df['res_k1']    = (df['Vflat_pred_k1']    - df['Vflat']) / df['Vflat'] * 100

    # ── Correlation analysis ──────────────────────────────────────────────
    lv2  = np.log10(df['v2'])
    lfh  = np.log10(df['f_h'])
    lv4  = np.log10(df['v4'])
    lfh2 = np.log10(df['f_h2'])
    lgm  = np.log10(df['GM'])
    lvf4 = np.log10(df['Vf4_SI'])

    sl_v2fh,   ic_v2fh,   r_v2fh,   _, _ = linregress(lfh,  lv2)
    sl_v4fh2,  ic_v4fh2,  r_v4fh2,  _, _ = linregress(lfh2, lv4)
    sl_btfr,   ic_btfr,   r_btfr,   _, _ = linregress(lgm,  lvf4)

    sc_v2fh  = np.std(lv2  - (sl_v2fh  * lfh  + ic_v2fh))
    sc_v4fh2 = np.std(lv4  - (sl_v4fh2 * lfh2 + ic_v4fh2))
    sc_btfr  = np.std(lvf4 - (sl_btfr  * lgm  + ic_btfr))

    # ── Print scorecard ───────────────────────────────────────────────────
    a0_lit = 1.20e-10
    print()
    print(f"    {'Relation':<35} {'Slope':>7}  {'r':>6}  {'σ (dex)':>8}")
    print(f"    {'─'*62}")
    print(f"    {'v² vs f_h  (Light units identity)':<35} "
          f"{sl_v2fh:>7.4f}  {r_v2fh:>6.4f}  {sc_v2fh:>8.4f}")
    print(f"    {'v⁴ vs f_h² (squared)':<35} "
          f"{sl_v4fh2:>7.4f}  {r_v4fh2:>6.4f}  {sc_v4fh2:>8.4f}")
    print(f"    {'V_flat⁴ vs G×M_bar  (BTFR)':<35} "
          f"{sl_btfr:>7.4f}  {r_btfr:>6.4f}  {sc_btfr:>8.4f}")
    print()
    print(f"    HM V_flat prediction:")
    print(f"      k=1   (exact v⁴=f_h²): |res|={df['res_k1'].abs().mean():.2f}%  "
          f"bias={df['res_k1'].mean():+.2f}%")
    print(f"      k=√2  (geomean model): |res|={df['res_sqrt2'].abs().mean():.2f}%  "
          f"bias={df['res_sqrt2'].mean():+.2f}%")
    print()
    print(f"    Per-galaxy a₀ = V_flat⁴ / (G×M_bar):")
    print(f"      Median:     {df['a0_obs'].median():.3e} m/s²")
    print(f"      Mean:       {df['a0_obs'].mean():.3e} m/s²")
    print(f"      Literature: {a0_lit:.3e} m/s²  (McGaugh+2016)")
    print(f"      Scatter σ:  {np.std(np.log10(df['a0_obs'])):.3f} dex")

    # ── Save stats text ───────────────────────────────────────────────────
    stats_path = output_dir / 'btfr_stats.txt'
    with open(stats_path, 'w', encoding='utf-8') as f:
        f.write("BTFR / Light Units Identity -- Numerical Results\n")
        f.write("="*55 + "\n\n")
        f.write(f"Sample: {n} galaxies (Vflat > 0)\n\n")
        f.write(f"v^2 vs f_h:\n")
        f.write(f"  slope     = {sl_v2fh:.4f}  (HM theory: 1.000 with k=1)\n")
        f.write(f"  r         = {r_v2fh:.4f}\n")
        f.write(f"  scatter   = {sc_v2fh:.4f} dex\n\n")
        f.write(f"V_flat^4 vs G*M_bar:\n")
        f.write(f"  slope     = {sl_btfr:.4f}  (theory: 1.000)\n")
        f.write(f"  r         = {r_btfr:.4f}\n")
        f.write(f"  scatter   = {sc_btfr:.4f} dex\n\n")
        f.write(f"HM V_flat prediction (k=sqrt(2), our model):\n")
        f.write(f"  |res| mean = {df['res_sqrt2'].abs().mean():.2f}%\n")
        f.write(f"  bias       = {df['res_sqrt2'].mean():+.2f}%\n\n")
        f.write(f"Per-galaxy a0 = V_flat^4/(G*M_bar):\n")
        f.write(f"  median = {df['a0_obs'].median():.3e} m/s^2\n")
        f.write(f"  mean   = {df['a0_obs'].mean():.3e} m/s^2\n")
        f.write(f"  scatter(log) = {np.std(np.log10(df['a0_obs'])):.3f} dex\n")
        f.write(f"  literature a0 = {a0_lit:.3e} m/s^2 (McGaugh+2016)\n")

    # ── Save per-galaxy table ─────────────────────────────────────────────
    out_path = output_dir / 'btfr_per_galaxy.csv'
    keep = ['name', 'T', 'f_gas',
            'M_bar_kg', 'Rdisk_m', 'r_h', 'f_h', 'a_min', 'a_3D', 'a_2D',
            'Vflat', 'v', 'v2', 'v4', 'f_h2', 'GM', 'Vf4_SI',
            'a0_obs', 'Vflat_pred_sqrt2', 'Vflat_pred_k1',
            'res_sqrt2', 'res_k1']
    df[keep].to_csv(out_path, index=False)
    print(f"    Written → {out_path.name}")
    print(f"    Written → {stats_path.name}")

    return out_path, df
