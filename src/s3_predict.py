"""
s3_predict.py — Compute model velocity predictions at each ring.

MODELS:
  V_newton — Newtonian gravity from baryons only
  V_rar    — McGaugh+2016 RAR (1 free parameter g†)
  V_HM     — Horizon Model, 0 free parameters

HORIZON MODEL:
  a_min = G × M_bar / (√2 × R_disk²)   per galaxy, from photometry
  g_eff = g_bar × √(1 + a_min / g_bar)
  V_HM  = √(g_eff × r)
"""
import pathlib
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from physics import hm_velocity, newton_velocity, rar_velocity, K_GEOM


def run(gbar_csv, output_dir):
    output_dir = pathlib.Path(output_dir)
    print("  Step 3 — Model predictions")
    print(f"    a_min = G×M / (√2 × R_disk²)   k = √2 = {K_GEOM:.6f}  (not fitted)")

    df = pd.read_csv(gbar_csv)

    df['V_newton'] = newton_velocity(df['g_bar'], df['r_m'])
    df['V_rar']    = rar_velocity(df['g_bar'], df['r_m'])
    df['V_HM']     = hm_velocity(df['g_bar'], df['r_m'], df['a_min_local'])

    g = np.maximum(df['g_bar'].values, 1e-30)
    df['boost_factor'] = np.sqrt(1.0 + df['a_min_local'].values / g)
    df['g_eff']        = g * df['boost_factor']

    print(f"    Galaxies: {df['name'].nunique()}  |  Rings: {len(df)}")
    print(f"    boost range: {df['boost_factor'].min():.3f} – {df['boost_factor'].max():.1f}×")

    out = output_dir / 'predictions.csv'
    df.to_csv(out, index=False)
    print(f"    Written → {out.name}")
    return out
