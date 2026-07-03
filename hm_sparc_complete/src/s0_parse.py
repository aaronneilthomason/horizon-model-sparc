"""
s0_parse.py — Parse SPARC MRT files into clean CSVs.

Reads the three raw SPARC Machine-Readable Table files and writes
three CSVs that all downstream steps read from.

OUTPUT FILES:
  rotcurves.csv   — per-ring photometric + kinematic data (3391 rows)
  galaxies.csv    — per-galaxy photometric properties (175 rows)
  btfr.csv        — Baryonic Tully-Fisher table (153 rows)

NOTE ON COLUMN TYPES:
  rotcurves.csv contains BOTH photometric columns (Vgas, Vdisk, Vbul, R)
  AND kinematic columns (Vobs, e_Vobs).  Step 1 (s1_sample.py) will
  separate them: kinematic columns go to validation/, photometric columns
  go to the working data.
"""

import re, pathlib
import numpy as np
import pandas as pd


def _read_mrt(path):
    """Parse a CDS-format MRT file into a DataFrame using byte-range column specs."""
    lines = pathlib.Path(path).read_text(encoding='utf-8', errors='replace').splitlines()

    sep_idx = [i for i, l in enumerate(lines) if re.match(r'^-{5,}', l.strip())]
    if len(sep_idx) >= 2:
        header = lines[:sep_idx[-1]+1]
        data   = [l for l in lines[sep_idx[-1]+1:] if l.strip() and not l.startswith('#')]
    else:
        header, data = [], [l for l in lines if l.strip()]

    col_defs = []
    for l in header:
        m = re.match(r'^\s*(\d+)-\s*(\d+)\s+(\S+)\s+(\S+)\s+(\S+)', l)
        if m:
            col_defs.append((int(m.group(1))-1, int(m.group(2)),
                             m.group(5), m.group(3)))

    if not col_defs:
        return pd.read_csv(path, comment='#', sep=r'\s+', header=None)

    rows = []
    for l in data:
        row = {}
        for start, end, name, fmt in col_defs:
            raw = l[start:end].strip() if len(l) > start else ''
            if fmt.startswith('A'):
                row[name] = raw
            else:
                try:    row[name] = float(raw) if raw not in ('','---','...') else np.nan
                except: row[name] = np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def parse_rotcurves(path):
    df = _read_mrt(path)
    df.columns = [c.strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        cl = c.lower()
        if cl in ('id','galaxy','name'):           rename[c] = 'name'
        elif cl == 'r':                             rename[c] = 'R'
        elif cl in ('vobs','v_obs'):                rename[c] = 'Vobs'
        elif cl in ('e_vobs','e_v_obs','errv'):     rename[c] = 'e_Vobs'
        elif cl in ('vgas','v_gas'):                rename[c] = 'Vgas'
        elif cl in ('vdisk','v_disk'):              rename[c] = 'Vdisk'
        elif cl in ('vbul','v_bul','vbulge'):       rename[c] = 'Vbul'
    df = df.rename(columns=rename)
    for col in ('Vgas','Vdisk','Vbul'):
        if col not in df.columns: df[col] = 0.0
        df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0.0)
    required = ['name','R','Vobs','e_Vobs','Vgas','Vdisk','Vbul']
    missing  = [c for c in required if c not in df.columns]
    if missing: raise RuntimeError(f"rotcurves MRT missing: {missing}")
    df['name'] = df['name'].astype(str).str.strip()
    for c in ('R','Vobs','e_Vobs'):
        df[c] = pd.to_numeric(df[c], errors='coerce')
    return df[df['R'] > 0][required].reset_index(drop=True)


def parse_galaxies(mrt_path, clean_csv=None):
    if clean_csv and pathlib.Path(clean_csv).exists():
        df = pd.read_csv(clean_csv)
        df.columns = [c.strip() for c in df.columns]
        for c in df.columns:
            if c.lower() in ('galaxy','id','name'): df = df.rename(columns={c:'name'}); break
        df['name'] = df['name'].astype(str).str.strip()
        return df
    df = _read_mrt(mrt_path)
    df.columns = [c.strip() for c in df.columns]
    rename = {}
    for c in df.columns:
        cl = c.lower().replace('[','').replace(']','')
        if   cl in ('galaxy','id','name'):    rename[c] = 'name'
        elif 'l36' in cl:                     rename[c] = 'L36_1e9Lsun'
        elif cl in ('rdisk','rdisk_kpc'):     rename[c] = 'Rdisk_kpc'
        elif 'mhi' in cl:                     rename[c] = 'MHI_1e9Msun'
        elif 'rhi' in cl:                     rename[c] = 'RHI_kpc'
        elif cl == 'vflat':                   rename[c] = 'Vflat_kms'
        elif cl == 'e_vflat':                 rename[c] = 'e_Vflat_kms'
        elif cl == 'q':                       rename[c] = 'Q'
        elif cl == 't':                       rename[c] = 'T'
        elif cl in ('d','d_mpc'):             rename[c] = 'D_Mpc'
        elif 'inc' in cl and 'e_' not in cl: rename[c] = 'Inc_deg'
    df = df.rename(columns=rename)
    if 'name' in df.columns:
        df['name'] = df['name'].astype(str).str.strip()
    return df


def parse_btfr(path):
    df = _read_mrt(path)
    df.columns = [c.strip() for c in df.columns]
    for c in df.columns:
        if c.lower() in ('galaxy','id','name'):
            df = df.rename(columns={c:'name'}); break
    if 'name' in df.columns:
        df['name'] = df['name'].astype(str).str.strip()
    return df


def run(data_dir, output_dir):
    data_dir   = pathlib.Path(data_dir)
    output_dir = pathlib.Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    print("  Step 0 — Parse MRT files")

    rc  = parse_rotcurves(data_dir / 'MassModels_Lelli2016c_mrt.txt')
    gal = parse_galaxies(data_dir / 'SPARC_Lelli2016c_mrt.txt',
                         clean_csv=data_dir / 'sparc_table1_clean.csv')
    bt  = parse_btfr(data_dir / 'BTFR_Lelli2019_mrt.txt')

    rc_out  = output_dir / 'rotcurves.csv'
    gal_out = output_dir / 'galaxies.csv'
    bt_out  = output_dir / 'btfr.csv'

    rc.to_csv(rc_out,   index=False)
    gal.to_csv(gal_out, index=False)
    bt.to_csv(bt_out,   index=False)

    print(f"    rotcurves.csv  : {len(rc):5d} rings")
    print(f"    galaxies.csv   : {len(gal):5d} galaxies")
    print(f"    btfr.csv       : {len(bt):5d} rows")
    return rc_out, gal_out, bt_out
