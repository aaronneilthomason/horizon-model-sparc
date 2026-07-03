"""
s1_sample.py — Sample selection and blind sequester of kinematic data.

TWO JOBS:
  1. Filter to the 162-galaxy defensible sample.
  2. Sequester ALL kinematic observables to validation/.
     The working data that leaves this step contains ONLY
     photometric inputs.  No velocity measurement appears.

WHAT GETS SEQUESTERED (kinematic — spectroscopy-derived):
  Per ring  → validation/kinematic_rings.csv
    Vobs      — observed rotation velocity [km/s]
                from HI 21cm or Hα spectroscopy
    e_Vobs    — measurement uncertainty on Vobs

  Per galaxy → validation/kinematic_galaxies.csv
    Vflat     — asymptotic flat rotation velocity [km/s]
                derived from the outer part of Vobs(r)
    e_Vflat   — uncertainty on Vflat

WHAT STAYS (photometric — imaging-derived):
  Per ring:   name, R, Vgas, Vdisk, Vbul
  Per galaxy: name, L36, MHI, Rdisk, Q, T, D, Inc

SAMPLE EXCLUSION CRITERIA (162 galaxies):
  Q > 2    — rotation curve does not trace equilibrium potential
             (Lelli, McGaugh & Schombert 2016)
  CamB     — "extremly exceptional results or peculiar kinematics"
             (Khelashvili et al. 2023, arXiv:1808.06140)
  PGC51017 — starburst dwarf, "rotation curve clearly does not trace
             the equilibrium gravitational potential"
             (Li, Lelli, McGaugh & Schombert 2018, A&A 615, A3)
"""

import pathlib
import numpy as np
import pandas as pd


LIT_EXCLUDE = {
    'CamB':     'Khelashvili+2023 — peculiar kinematics',
    'PGC51017': 'Li+2018 — starburst dwarf, not in equilibrium',
}


def _std(df, variants, new_name):
    """Rename first matching column from variants list."""
    for v in variants:
        if v in df.columns:
            df = df.rename(columns={v: new_name})
            return df
    return df


def run(rc_csv, gal_csv, output_dir, validation_dir):
    output_dir     = pathlib.Path(output_dir)
    validation_dir = pathlib.Path(validation_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    validation_dir.mkdir(parents=True, exist_ok=True)

    print("  Step 1 — Sample selection + sequester kinematic observables")

    rc  = pd.read_csv(rc_csv);  rc['name']  = rc['name'].astype(str).str.strip()
    gal = pd.read_csv(gal_csv); gal['name'] = gal['name'].astype(str).str.strip()

    # ── Standardise galaxy table column names ──────────────────────────────
    gal = _std(gal, ['L36_1e9Lsun','L36','L[3.6]'],        'L36')
    gal = _std(gal, ['MHI_1e9Msun','MHI'],                  'MHI')
    gal = _std(gal, ['Rdisk_kpc','Rdisk'],                   'Rdisk')
    gal = _std(gal, ['Vflat_kms','Vflat'],                   'Vflat')
    gal = _std(gal, ['e_Vflat_kms','e_Vflat'],               'e_Vflat')
    gal = _std(gal, ['Q'],                                    'Q')
    gal = _std(gal, ['T'],                                    'T')
    gal = _std(gal, ['D_Mpc','D'],                            'D_Mpc')
    gal = _std(gal, ['Inc_deg','Inc'],                        'Inc_deg')

    for col, fill in [('L36',0),('MHI',0),('Rdisk',1),('Q',3),('T',5),
                      ('Vflat',0),('e_Vflat',0)]:
        if col in gal.columns:
            gal[col] = pd.to_numeric(gal[col], errors='coerce').fillna(fill)

    # ── Apply sample cuts ──────────────────────────────────────────────────
    n_start    = gal['name'].nunique()
    q3_removed = sorted(gal[gal['Q'] > 2]['name'].tolist())
    gal_ok     = gal[(gal['Q'] <= 2) & (~gal['name'].isin(LIT_EXCLUDE))].copy()
    n_final    = len(gal_ok)

    print(f"    Full SPARC       : {n_start} galaxies")
    print(f"    Q > 2 removed    : {q3_removed}")
    for name, reason in LIT_EXCLUDE.items():
        in_q2 = name in gal[gal['Q'] <= 2]['name'].values
        print(f"    Lit. excluded    : {name}  [{reason}]"
              + (" (would have passed Q cut)" if in_q2 else ""))
    print(f"    Final sample     : {n_final} galaxies")

    # ── Merge rotation curves with galaxy properties ───────────────────────
    gal_cols = ['name','L36','MHI','Rdisk','Q','T']
    for opt in ('D_Mpc','Inc_deg'):
        if opt in gal_ok.columns: gal_cols.append(opt)

    df = rc.merge(gal_ok[gal_cols], on='name', how='inner')
    df = df[df['R'] > 0].copy()

    # ── SEQUESTER 1: per-ring kinematic observables ────────────────────────
    kin_rings = df[['name','R','Vobs','e_Vobs']].copy()
    kr_path   = validation_dir / 'kinematic_rings.csv'
    kin_rings.to_csv(kr_path, index=False)

    # ── SEQUESTER 2: per-galaxy kinematic observables ─────────────────────
    kin_gal_cols = ['name','Vflat']
    if 'e_Vflat' in gal_ok.columns: kin_gal_cols.append('e_Vflat')
    kin_gal = gal_ok[gal_ok['name'].isin(df['name'].unique())][kin_gal_cols].copy()
    kg_path = validation_dir / 'kinematic_galaxies.csv'
    kin_gal.to_csv(kg_path, index=False)

    print(f"\n    ┌─ SEQUESTERED TO validation/ (analysis will not read these) ─┐")
    print(f"    │  {kr_path.name:<20} — Vobs, e_Vobs per ring           │")
    print(f"    │  {kg_path.name:<20} — Vflat per galaxy                │")
    print(f"    └────────────────────────────────────────────────────────────┘")

    # ── Working data: photometric inputs ONLY — no Vobs, no Vflat ─────────
    drop_cols = ['Vobs','e_Vobs']
    work = df.drop(columns=[c for c in drop_cols if c in df.columns]).copy()

    n_rings = len(work)
    n_gals  = work['name'].nunique()
    print(f"\n    Working data     : {n_gals} galaxies, {n_rings} rings")
    print(f"    Columns kept     : {list(work.columns)}")

    out = output_dir / 'working_photometric.csv'
    work.to_csv(out, index=False)
    print(f"    Written          → {out.name}")

    return out, kr_path, kg_path
