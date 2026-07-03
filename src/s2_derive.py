"""
s2_derive.py — Derive baryonic quantities and local a_min from photometry.

INPUT:  working_photometric.csv
OUTPUT: working_with_gbar.csv  (adds Vbar, f_gas, ml, g_bar, r_m,
                                 r_h, f_h, a_min_local)

LOCAL MINIMUM ACCELERATION — geometric mean of 3D and 2D limits:

    a_min = G × M_bar / (√2 × R_disk²)
          = √( G×M/R² × G×M/(2R²) )
          = √( a_3D × a_2D )

The factor √2 comes from the HM ratio structure applied to disk geometry:
  - 3D point-mass Rindler horizon: d_3D = R_disk / f_h
  - 2D sheet Rindler horizon:      d_2D = 2 × R_disk / f_h
  - Geometric mean:                d_gm = √2 × R_disk / f_h
  → a_min = c² / d_gm = G×M / (√2 × R_disk²)

No fitted parameter. √2 is the exact geometric-mean factor.
"""
import pathlib
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from physics import gas_fraction, ml_star, v_bar, g_bar, local_amin
from physics import G, C, KPC, PC, MSUN, ML_GAS, K_GEOM


def run(working_csv, output_dir):
    output_dir = pathlib.Path(output_dir)
    print("  Step 2 — Derive baryonic quantities + local a_min (geometric mean)")

    df = pd.read_csv(working_csv)
    df['name'] = df['name'].astype(str).str.strip()

    # Gas fraction and M/L ratio
    df['f_gas'] = gas_fraction(df['L36'], df['MHI'])
    df['ml']    = ml_star(df['f_gas'])

    # Baryonic velocity and acceleration per ring
    df['Vbar']  = v_bar(df['Vgas'], df['Vdisk'], df['Vbul'], df['ml'])
    df['r_m']   = df['R'] * KPC
    df['g_bar'] = g_bar(df['Vbar'], df['r_m'])

    # Baryonic mass and disk radius in SI
    df['M_bar_kg'] = (df['ml'] * df['L36'] + ML_GAS * df['MHI']) * 1e9 * MSUN
    df['Rdisk_m']  = df['Rdisk'] * KPC

    # Haug gravitational radius: r_h = GM/c²
    df['r_h'] = G * df['M_bar_kg'] / C**2

    # Compactness ratio: f_h = r_h / R_disk  (dimensionless)
    df['f_h'] = df['r_h'] / df['Rdisk_m']

    # Local a_min: geometric mean of 3D and 2D Rindler horizon limits
    # a_min = G×M / (√2 × R_disk²)  — per galaxy, broadcast to all rings
    df['a_min_local'] = local_amin(df['M_bar_kg'], df['Rdisk_m'])

    # Both limiting values for reference
    df['a_3D'] = G * df['M_bar_kg'] / df['Rdisk_m']**2        # point-mass limit
    df['a_2D'] = G * df['M_bar_kg'] / (2 * df['Rdisk_m']**2)  # thin-sheet limit

    # Diagnostics
    gal = df.groupby('name').first()
    n   = gal.shape[0]
    print(f"    Galaxies: {n}  |  Rings: {len(df)}")
    print(f"    f_h (compactness) range : {gal['f_h'].min():.3e} – {gal['f_h'].max():.3e}")
    print(f"    a_3D range              : {gal['a_3D'].min():.2e} – {gal['a_3D'].max():.2e} m/s²")
    print(f"    a_2D range              : {gal['a_2D'].min():.2e} – {gal['a_2D'].max():.2e} m/s²")
    print(f"    a_min (geomean) range   : {gal['a_min_local'].min():.2e} – {gal['a_min_local'].max():.2e} m/s²")
    print(f"    a_min median            : {gal['a_min_local'].median():.3e} m/s²")
    print(f"    k = √2 = {K_GEOM:.6f}  (not fitted)")

    out = output_dir / 'working_with_gbar.csv'
    df.to_csv(out, index=False)
    print(f"    Written → {out.name}")
    return out
