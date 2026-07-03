"""
s4_compare.py — Open the blind: compare predictions vs kinematic observables.

This is the FIRST step that reads from validation/.
Everything before this ran without seeing Vobs or Vflat.

TWO COMPARISONS:
  1. V_HM(r)  vs  Vobs(r)     — ring-by-ring rotation curve fit
  2. V_HM(r_last)  vs  Vflat  — predicted asymptotic velocity vs observed flat velocity

OUTPUTS:
  results_rings.csv    — per-ring predictions + residuals
  results_galaxies.csv — per-galaxy summary statistics
"""

import pathlib
import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from physics import pct_residual


def run(predictions_csv, validation_dir, output_dir):
    validation_dir = pathlib.Path(validation_dir)
    output_dir     = pathlib.Path(output_dir)
    print("  Step 4 — Open the blind: compare predictions vs observations")

    pred = pd.read_csv(predictions_csv)
    pred['name'] = pred['name'].astype(str).str.strip()

    # ── Load sequestered kinematic observables ─────────────────────────────
    kr   = pd.read_csv(validation_dir / 'kinematic_rings.csv')
    kg   = pd.read_csv(validation_dir / 'kinematic_galaxies.csv')
    kr['name'] = kr['name'].astype(str).str.strip()
    kg['name'] = kg['name'].astype(str).str.strip()

    print(f"    Loaded: {len(kr)} kinematic ring measurements")
    print(f"    Loaded: {len(kg)} kinematic galaxy summaries (Vflat)")

    # ── Merge predictions with Vobs ────────────────────────────────────────
    df = pred.merge(kr[['name','R','Vobs','e_Vobs']], on=['name','R'], how='inner')
    df = df[df['Vobs'] > 0].copy()

    # ── Ring-by-ring residuals ─────────────────────────────────────────────
    for col in ('V_newton','V_rar','V_HM'):
        df[f'res_{col}'] = pct_residual(df[col], df['Vobs'])

    # ── Per-galaxy statistics ──────────────────────────────────────────────
    gal_stats = df.groupby('name').agg(
        n_rings       =('R',        'count'),
        mean_res_HM   =('res_V_HM', lambda x: x.abs().mean()),
        bias_HM       =('res_V_HM', 'mean'),
        mean_res_rar  =('res_V_rar',lambda x: x.abs().mean()),
        bias_rar      =('res_V_rar','mean'),
        mean_res_newt =('res_V_newton',lambda x: x.abs().mean()),
        V_HM_last     =('V_HM',     'last'),   # outermost ring
        V_newt_last   =('V_newton', 'last'),
        R_last        =('R',        'max'),
        g_bar_last    =('g_bar',    'last'),
        boost_last    =('boost_factor','last'),
    ).reset_index()

    # Merge with Vflat for the asymptotic comparison
    gal_stats = gal_stats.merge(kg, on='name', how='left')
    has_vflat = gal_stats['Vflat'].notna() & (gal_stats['Vflat'] > 0)
    gal_stats.loc[has_vflat, 'res_Vflat'] = pct_residual(
        gal_stats.loc[has_vflat,'V_HM_last'],
        gal_stats.loc[has_vflat,'Vflat']
    )

    # ── Print scorecard ────────────────────────────────────────────────────
    n_gal = df['name'].nunique()
    n_pts = len(df)
    n_vf  = has_vflat.sum()

    print(f"\n    ┌─────────────────────────────────────────────────────────────┐")
    print(f"    │  RESULTS — {n_gal} galaxies, {n_pts} rings                            │")
    print(f"    ├─────────────────────────────────────────────────────────────┤")
    print(f"    │  {'Model':<14} {'|res| mean':>10}  {'Bias':>8}  {'≤20%':>6}  {'Params':>6}  │")
    print(f"    ├─────────────────────────────────────────────────────────────┤")
    for col, label, par in [
        ('res_V_newton','Newton',    '0'),
        ('res_V_rar',   'RAR',       '1'),
        ('res_V_HM',    'HM ★',      '0'),
    ]:
        r   = df[col]
        w20 = (r.abs() <= 20).mean() * 100
        print(f"    │  {label:<14} {r.abs().mean():>10.2f}%  {r.mean():>+8.2f}%  "
              f"{w20:>5.0f}%  {par:>6}  │")
    print(f"    ├─────────────────────────────────────────────────────────────┤")

    # Vflat comparison
    vf_sub = gal_stats[has_vflat]
    if len(vf_sub) > 0:
        vf_res = vf_sub['res_Vflat'].abs().mean()
        vf_bias= vf_sub['res_Vflat'].mean()
        print(f"    │  HM vs Vflat   {vf_res:>10.2f}%  {vf_bias:>+8.2f}%         "
              f"(n={n_vf})  │")
    print(f"    └─────────────────────────────────────────────────────────────┘")

    # ── Save ──────────────────────────────────────────────────────────────
    out_rings = output_dir / 'results_rings.csv'
    out_gals  = output_dir / 'results_galaxies.csv'
    df.to_csv(out_rings, index=False)
    gal_stats.to_csv(out_gals, index=False)
    print(f"\n    Written → {out_rings.name}")
    print(f"    Written → {out_gals.name}")

    return out_rings, out_gals, df, gal_stats
