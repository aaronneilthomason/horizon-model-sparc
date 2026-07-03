#!/usr/bin/env python3
"""
run.py — Horizon Model Complete SPARC Pipeline
===============================================

Reproduces all results and figures from:

  "Tully-Fisher Solved: The Flat Velocity Encodes the Horizon
   Fraction in Light Units"

  Thomason, A. (2026)

WHAT THIS PIPELINE DOES:
  Steps 0–4  Rotation curve analysis (162 SPARC galaxies, blind)
  Step 5     Baryonic Tully-Fisher / Light-units identity (v² = f_h)
  Step 6     All publication figures

PHYSICAL MODEL:
  Horizon Model axiom: d = c²/a

  Local minimum acceleration per galaxy (geometric mean of Rindler
  horizon limits for 3D and 2D disk geometry):

      a_min = G × M_bar / (√2 × R_disk²)

  k = √2 is not fitted — it is the geometric mean of:
      d_3D = R_disk / f_h       (3D point-mass Rindler horizon)
      d_2D = 2 × R_disk / f_h  (2D infinite-sheet Rindler horizon)

  Interpolation formula (McCulloch 2017 Eq. 8):
      g_eff = g_bar × √(1 + a_min / g_bar)
      V_HM  = √(g_eff × r)

TULLY-FISHER IDENTITY:
  In Light units (c = 1):
      f_h  = G M_bar / (c² R_disk)   [compactness ratio]
      v²   ≈ f_h                      [approximate; r = 0.923]
      v⁴   = f_h² / k                [exact in deep-QI limit]
  With k=1:  v⁴ = f_h² exactly → a₀ = GM/R_disk² per galaxy
  With k=√2: v⁴ = f_h²/√2  →  −0.55% V_flat bias

BLIND ANALYSIS:
  Kinematic observables (Vobs, Vflat) are sequestered in validation/
  before the model runs.  Steps 0–4 cannot read validation/.
  Step 5 opens Vflat for the BTFR comparison.

SAMPLE:
  162 galaxies — Q ≤ 2 (Lelli+2016 standard), excluding:
    CamB     (Khelashvili+2023 — peculiar kinematics)
    PGC51017 (Li+2018 — starburst, not in equilibrium)

INPUTS (place in data/):
  MassModels_Lelli2016c_mrt.txt
  SPARC_Lelli2016c_mrt.txt
  BTFR_Lelli2019_mrt.txt
  sparc_table1_clean.csv

USAGE:
  python run.py                    # full run
  python run.py --no-plots         # skip figures
  python run.py --outdir results/  # custom output directory

REQUIREMENTS:
  Python 3.8+, numpy, pandas, matplotlib, scipy
"""

import argparse
import pathlib
import sys
import time

# ── Windows UTF-8 fix ──────────────────────────────────────────────────────
# Windows consoles default to cp1252. Reconfigure stdout/stderr to UTF-8
# so Unicode characters in print() output don't crash on Windows.
try:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    if hasattr(sys.stderr, 'reconfigure'):
        sys.stderr.reconfigure(encoding='utf-8', errors='replace')
except Exception:
    pass

ROOT = pathlib.Path(__file__).parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from src.s0_parse   import run as s0
from src.s1_sample  import run as s1
from src.s2_derive  import run as s2
from src.s3_predict import run as s3
from src.s4_compare import run as s4
from src.s5_btfr    import run as s5
from src.s6_plots   import run as s6
from physics        import K_GEOM


def bar(title, char='─', w=68):
    pad = max(0, (w - len(title) - 2) // 2)
    print(f"\n{char*pad} {title} {char*(w - pad - len(title) - 2)}")


def main():
    ap = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--data',      default='data',    help='Data directory')
    ap.add_argument('--outdir',    default='outputs', help='Output directory')
    ap.add_argument('--no-plots',  action='store_true', help='Skip figures')
    args = ap.parse_args()

    data_dir   = ROOT / args.data
    output_dir = ROOT / args.outdir
    valid_dir  = ROOT / 'validation'
    t0         = time.time()

    bar('HORIZON MODEL — COMPLETE SPARC PIPELINE', '═')
    print(f"""
  Rotation curve model:
    a_min = G M_bar / (√2 R_disk²)     k = √2 (not fitted)
    g_eff = g_bar × √(1 + a_min/g_bar)
    V_HM  = √(g_eff × r)

  Tully-Fisher identity (Light units, c = 1):
    v²  ≈ f_h   where f_h = G M_bar / (c² R_disk)
    v⁴  = f_h² / k   (exact in deep-QI limit)

  Sample:  162 galaxies  (Q ≤ 2, CamB + PGC51017 excluded)
  Data:    {data_dir}
  Outputs: {output_dir}
  Blinded: {valid_dir}  (steps 0–4 cannot read this)
""")

    bar('Step 0: Parse MRT files')
    rc_csv, gal_csv, bt_csv = s0(data_dir, output_dir)

    bar('Step 1: Sample selection + sequester kinematic data')
    work_csv, kr_path, kg_path = s1(rc_csv, gal_csv, output_dir, valid_dir)

    bar('Step 2: Derive baryonic quantities + local a_min')
    gbar_csv = s2(work_csv, output_dir)

    bar('Step 3: Model predictions  (no kinematic data used)')
    pred_csv = s3(gbar_csv, output_dir)

    bar('Step 4: Open blind — rotation curve scores')
    rings_csv, gals_csv, df_rings, df_gals = s4(pred_csv, valid_dir, output_dir)

    bar('Step 5: Tully-Fisher / Light-units identity')
    btfr_csv, df_btfr = s5(gbar_csv, valid_dir, output_dir)

    if not args.no_plots:
        bar('Step 6: Figures')
        s6(rings_csv, btfr_csv, output_dir)

    # ── Final summary ──────────────────────────────────────────────────────
    bar('RESULTS', '═')
    n_gal = df_rings['name'].nunique()
    n_pts = len(df_rings)
    print(f"""
  ROTATION CURVES ({n_gal} galaxies, {n_pts} rings):

  ┌──────────────────────────────────────────────────────────────┐
  │  Model          │ Mean |res| │   Bias   │ ≤20%  │ Params   │
  ├──────────────────────────────────────────────────────────────┤""")

    for col, label, par in [
        ('res_V_newton', 'Newton',    '0'),
        ('res_V_rar',    'RAR',       '1'),
        ('res_V_HM',     'HM ★',      '0'),
    ]:
        r   = df_rings[col]
        w20 = (r.abs() <= 20).mean() * 100
        print(f"  │  {label:<15} │ {r.abs().mean():>9.2f}% │ {r.mean():>+7.2f}% │ "
              f"{w20:>4.0f}%  │ {par:<8} │")

    print(f"  └──────────────────────────────────────────────────────────────┘")

    btfr_stats = (output_dir / 'btfr_stats.txt').read_text()
    print()
    print("  TULLY-FISHER / LIGHT UNITS:")
    for line in btfr_stats.splitlines()[3:12]:
        if line.strip():
            print(f"    {line}")

    print(f"\n  Outputs: {output_dir}")
    print(f"  Time:    {time.time()-t0:.0f}s\n")
    bar('', char='═')


if __name__ == '__main__':
    main()
