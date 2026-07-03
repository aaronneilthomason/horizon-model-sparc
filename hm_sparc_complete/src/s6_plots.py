"""
s6_plots.py — All publication figures for the Horizon Model SPARC analysis.

Produces four figures:

  fig1_btfr.png          BTFR: V_flat⁴ vs G×M_bar with HM prediction
  fig2_light_units.png   v² vs f_h identity (the paper's central claim)
  fig3_rotcurves.png     Best / median / worst rotation curves (3×3)
  fig4_overview.png      Acceleration plane + model scorecard

All figures use the same dark-background style for consistency.
"""

import pathlib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import linregress

import sys
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent))
from physics import G, C, BG, PANEL, AX, COLS, style_ax, K_GEOM


# ── shared colour palette ─────────────────────────────────────────────────
CMAP_T   = 'RdYlGn_r'   # morphological type
CMAP_ACC = 'plasma'     # acceleration

A0_LIT = 1.20e-10       # McGaugh+2016


def _cb(ax, sc, label):
    cb = plt.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label(label, color='#b0b0a8', fontsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='#808078', fontsize=7)
    return cb


# ── Figure 1: BTFR ────────────────────────────────────────────────────────

def fig_btfr(btfr_df, output_dir):
    """
    Three-panel BTFR figure:
      A. V_flat⁴ vs G×M_bar  (conventional BTFR)
      B. v² vs f_h            (Light-units identity)
      C. Per-galaxy a₀ distribution
    """
    df = btfr_df.copy()

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        'Baryonic Tully-Fisher Relation — SPARC 162-galaxy sample\n'
        'Horizon Model identity: v² = f_h  (v⁴ = f_h²) in Light units  (c = 1)',
        color='#d0d0c8', fontsize=11, fontweight='bold'
    )

    # ── A: V⁴ vs GM ──────────────────────────────────────────────────────
    ax = axes[0]
    sc = ax.scatter(np.log10(df['GM']), np.log10(df['Vf4_SI']),
                    c=df['T'], cmap=CMAP_T, vmin=0, vmax=11,
                    s=28, alpha=0.85, zorder=3, label='SPARC galaxies')

    gm_rng = np.array([df['GM'].min()*0.3, df['GM'].max()*3.0])

    # Literature line: V⁴ = GM × a₀_lit
    ax.plot(np.log10(gm_rng), np.log10(gm_rng * A0_LIT),
            color='#e8703a', lw=2, ls='--',
            label=f'a₀ = {A0_LIT:.2e}  (McGaugh+2016)', zorder=5)

    # HM prediction: V⁴ = GM × a_min  where a_min = GM/(√2 R²)
    ax.scatter(np.log10(df['GM']), np.log10(df['Vf4_SI'] * 0 + df['GM']**2 /
               (K_GEOM * df['Rdisk_m']**2 * df['GM'])),
               s=0)  # invisible — just to establish the logic below
    Vf4_hm = df['GM']**2 / (K_GEOM * df['Rdisk_m']**2)
    ax.scatter(np.log10(df['GM']), np.log10(Vf4_hm),
               s=8, alpha=0.5, color=COLS['hm'], zorder=2,
               label='HM: a_min = GM/(√2 R²)')

    # OLS fit to data
    sl, ic, r, _, _ = linregress(np.log10(df['GM']), np.log10(df['Vf4_SI']))
    ax.plot(np.log10(gm_rng), sl*np.log10(gm_rng)+ic,
            color='#5b9bd5', lw=1.5, ls=':',
            label=f'OLS  slope={sl:.3f}  r={r:.3f}', zorder=4)

    _cb(ax, sc, 'Morphological type T')
    style_ax(ax, 'BTFR: V_flat⁴ vs G × M_bar',
             'log₁₀( G × M_bar )  [m³ s⁻²]',
             'log₁₀( V_flat⁴ )  [m⁴ s⁻⁴]')
    ax.legend(fontsize=7.5, facecolor=PANEL, edgecolor='#444',
              labelcolor='#b0b0a8', loc='lower right')

    # ── B: v² vs f_h  (Light-units identity) ─────────────────────────────
    ax = axes[1]
    sc2 = ax.scatter(np.log10(df['f_h']), np.log10(df['v2']),
                     c=df['T'], cmap=CMAP_T, vmin=0, vmax=11,
                     s=28, alpha=0.85, zorder=3, label='SPARC galaxies')

    fh_rng = np.array([df['f_h'].min()*0.3, df['f_h'].max()*3.0])
    # Theoretical: v² = f_h  (k=1, exact)
    ax.plot(np.log10(fh_rng), np.log10(fh_rng),
            color=COLS['hm'], lw=2.5, ls='-',
            label='v² = f_h  (k=1, exact deep-QI)', zorder=5)
    # Geometric mean: v² = f_h/√2^(1/2) = f_h/2^(1/4)
    ax.plot(np.log10(fh_rng), np.log10(fh_rng / 2**0.25),
            color='#f0c040', lw=1.8, ls='--',
            label=f'v² = f_h/2^(1/4)  (k=√2 geomean)', zorder=4)
    # OLS fit
    sl2, ic2, r2, _, _ = linregress(np.log10(df['f_h']), np.log10(df['v2']))
    ax.plot(np.log10(fh_rng), sl2*np.log10(fh_rng)+ic2,
            color='#5b9bd5', lw=1.5, ls=':',
            label=f'OLS  slope={sl2:.3f}  r={r2:.3f}', zorder=4)

    _cb(ax, sc2, 'Morphological type T')
    style_ax(ax, 'Light units: v² vs f_h',
             'log₁₀( f_h = G M_bar / c² R_disk )',
             'log₁₀( v² = V_flat² / c² )')
    ax.legend(fontsize=7.5, facecolor=PANEL, edgecolor='#444',
              labelcolor='#b0b0a8', loc='upper left')

    # ── C: per-galaxy a₀ distribution ────────────────────────────────────
    ax = axes[2]
    log_a0 = np.log10(df['a0_obs'])
    bins = np.linspace(log_a0.min()-0.15, log_a0.max()+0.15, 35)
    ax.hist(log_a0, bins=bins, color=COLS['hm'], alpha=0.82, edgecolor='#222')

    ax.axvline(np.log10(A0_LIT), color='#e8703a', lw=2, ls='--',
               label=f'McGaugh+2016  a₀={A0_LIT:.2e}')
    ax.axvline(np.log10(df['a0_obs'].median()), color='#f0c040', lw=2,
               label=f'Sample median  {df["a0_obs"].median():.2e}')
    ax.axvline(np.log10(df['a_min'].median()), color='#5b9bd5', lw=1.5, ls=':',
               label=f'HM a_min median  {df["a_min"].median():.2e}')

    style_ax(ax, 'Per-galaxy a₀ = V_flat⁴ / (G M_bar)',
             'log₁₀( a₀ )  [m s⁻²]', 'N galaxies')
    ax.legend(fontsize=7.5, facecolor=PANEL, edgecolor='#444',
              labelcolor='#b0b0a8')
    ax.text(0.97, 0.97,
            f'n = {len(df)}\n'
            f'median = {df["a0_obs"].median():.2e}\n'
            f'σ(log) = {log_a0.std():.3f} dex',
            transform=ax.transAxes, ha='right', va='top', fontsize=8,
            color='#b0b0a8',
            bbox=dict(boxstyle='round,pad=0.3', fc=PANEL, ec='#444'))

    plt.tight_layout()
    out = output_dir / 'fig1_btfr.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    return out


# ── Figure 2: Light-units summary ─────────────────────────────────────────

def fig_light_units(btfr_df, output_dir):
    """
    Two-panel: v⁴ vs f_h² and V_flat predicted vs observed.
    """
    df = btfr_df.copy()

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        'Tully-Fisher solved in Light units — Horizon Model\n'
        'v⁴ = f_h² / k  where k = √2 (geometric mean, 0 free parameters)',
        color='#d0d0c8', fontsize=11, fontweight='bold'
    )

    # ── A: v⁴ vs f_h² ────────────────────────────────────────────────────
    ax = axes[0]
    sc = ax.scatter(np.log10(df['f_h2']), np.log10(df['v4']),
                    c=df['T'], cmap=CMAP_T, vmin=0, vmax=11,
                    s=28, alpha=0.85, zorder=3)
    rng = np.array([df['f_h2'].min()*0.3, df['f_h2'].max()*3])
    ax.plot(np.log10(rng), np.log10(rng),
            color=COLS['hm'], lw=2.5, ls='-',
            label='v⁴ = f_h²  (k=1, exact)', zorder=5)
    ax.plot(np.log10(rng), np.log10(rng / K_GEOM),
            color='#f0c040', lw=1.8, ls='--',
            label=f'v⁴ = f_h²/√2  (k=√2, our model)', zorder=4)
    sl, ic, r, _, _ = linregress(np.log10(df['f_h2']), np.log10(df['v4']))
    ax.plot(np.log10(rng), sl*np.log10(rng)+ic,
            color='#5b9bd5', lw=1.5, ls=':',
            label=f'OLS slope={sl:.3f}  r={r:.3f}', zorder=4)
    _cb(ax, sc, 'T')
    style_ax(ax, 'v⁴ vs f_h²  (Light units — squared)',
             'log₁₀( f_h² )', 'log₁₀( v⁴ )')
    ax.legend(fontsize=7.5, facecolor=PANEL, edgecolor='#444',
              labelcolor='#b0b0a8')

    # ── B: V_flat predicted vs observed ──────────────────────────────────
    ax = axes[1]
    lim_hi = max(df['Vflat'].max(), df['Vflat_pred_sqrt2'].max()) * 1.08
    sc2 = ax.scatter(df['Vflat'], df['Vflat_pred_sqrt2'],
                     c=df['T'], cmap=CMAP_T, vmin=0, vmax=11,
                     s=28, alpha=0.85, zorder=3,
                     label='k=√2 (our model)')
    ax.scatter(df['Vflat'], df['Vflat_pred_k1'],
               s=12, alpha=0.4, color='#888880', zorder=2,
               label='k=1 (exact identity, over-predicts)')
    ax.plot([0, lim_hi], [0, lim_hi], color='#888', lw=1, ls='--', label='1:1')

    res_k2  = df['res_sqrt2']
    res_k1  = df['res_k1']
    ax.text(0.03, 0.97,
            f'k=√2: |res|={res_k2.abs().mean():.1f}%  bias={res_k2.mean():+.1f}%\n'
            f'k=1:  |res|={res_k1.abs().mean():.1f}%  bias={res_k1.mean():+.1f}%',
            transform=ax.transAxes, ha='left', va='top', fontsize=8.5,
            color='#c0c0b8',
            bbox=dict(boxstyle='round,pad=0.3', fc=PANEL, ec='#555'))

    _cb(ax, sc2, 'Morphological type T')
    style_ax(ax, 'V_flat predicted vs observed\nV_flat_pred = (G M_bar × a_min)^(1/4)',
             'V_flat observed  (km/s)', 'V_flat predicted  (km/s)')
    ax.legend(fontsize=7.5, facecolor=PANEL, edgecolor='#444',
              labelcolor='#b0b0a8')
    ax.set_xlim(0, lim_hi); ax.set_ylim(0, lim_hi)

    plt.tight_layout()
    out = output_dir / 'fig2_light_units.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    return out


# ── Figure 3: Rotation curve mosaic ──────────────────────────────────────

def fig_rotcurves(results_df, output_dir, n_each=3):
    """3×3 mosaic: n_each best / median / worst rotation curves."""
    gal_res = results_df.groupby('name')['res_V_HM'].apply(
        lambda x: x.abs().mean()).sort_values()
    n = len(gal_res)

    picks  = (list(gal_res.head(n_each).index) +
              list(gal_res.iloc[n//2-1:n//2+n_each-1].index) +
              list(gal_res.tail(n_each).index))
    groups = ['Best']*n_each + ['Median']*n_each + ['Worst']*n_each
    gcols  = {'Best': COLS['hm'], 'Median': '#f0c040', 'Worst': COLS['bad']}

    fig, axes = plt.subplots(3, n_each, figsize=(5*n_each, 13))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        'Horizon Model rotation curves — Best / Median / Worst\n'
        'a_min = G M_bar / (√2 R_disk²) per galaxy  ·  0 free parameters',
        color='#d0d0c8', fontsize=11, fontweight='bold', y=1.00
    )
    axes = axes.flatten()

    for i, (name, grp) in enumerate(zip(picks, groups)):
        ax  = axes[i]
        sub = results_df[results_df['name'] == name].sort_values('R')
        bias     = sub['res_V_HM'].mean()
        mean_res = sub['res_V_HM'].abs().mean()

        ax.errorbar(sub['R'], sub['Vobs'], yerr=sub['e_Vobs'],
                    fmt='o', color=COLS['obs'], ms=4.5, lw=1.5,
                    label='V_obs (observed)', zorder=5)
        ax.plot(sub['R'], sub['Vbar'],     color=COLS['vbar'],   lw=1.2,
                ls=':', label='V_bar (baryons)')
        ax.plot(sub['R'], sub['V_newton'], color=COLS['newton'], lw=1.2,
                ls='--', label='Newton')
        ax.plot(sub['R'], sub['V_rar'],    color=COLS['rar'],    lw=1.2,
                ls='-.', label='RAR  (1 param)')
        ax.plot(sub['R'], sub['V_HM'],     color=gcols[grp],     lw=2.2,
                ls='-', label='HM  (0 params)')

        ax.set_facecolor(PANEL)
        ax.tick_params(colors=AX, labelsize=8)
        for sp in ax.spines.values(): sp.set_edgecolor('#333330')
        ax.grid(True, color='#1e1e1c', lw=0.5, ls='--')
        ax.set_title(f'{name}  [{grp}]', color='#d0d0c8',
                     fontsize=9, fontweight='bold', pad=3)
        ax.set_xlabel('R  (kpc)', color=AX, fontsize=8)
        ax.set_ylabel('V  (km/s)', color=AX, fontsize=8)
        ax.set_xlim(left=0); ax.set_ylim(bottom=0)
        ax.text(0.97, 0.05,
                f'|res| = {mean_res:.0f}%\nbias = {bias:+.0f}%',
                transform=ax.transAxes, ha='right', va='bottom',
                fontsize=7.5, color='#a0a098',
                bbox=dict(boxstyle='round,pad=0.25', fc=PANEL,
                          ec='#444', alpha=0.9))
        if i == 0:
            ax.legend(fontsize=6.5, facecolor=PANEL, edgecolor='#333',
                      labelcolor='#b0b0a8', loc='upper left')

    plt.tight_layout()
    out = output_dir / 'fig3_rotcurves.png'
    plt.savefig(out, dpi=140, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    return out


# ── Figure 4: Overview ────────────────────────────────────────────────────

def fig_overview(results_df, output_dir):
    """Acceleration plane + model comparison bar chart."""
    n_gal = results_df['name'].nunique()
    n_pts = len(results_df)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor(BG)
    fig.suptitle(
        f'Horizon Model — SPARC 162-galaxy blind analysis  '
        f'({n_gal} galaxies, {n_pts} ring measurements)\n'
        f'a_min = G M_bar/(√2 R²)  ·  k=√2 from disk geometry  ·  0 free parameters',
        color='#d0d0c8', fontsize=11, fontweight='bold'
    )

    # ── Acceleration plane ────────────────────────────────────────────────
    ax = axes[0]
    g_obs = results_df['Vobs']**2 * 1e6 / results_df['r_m']
    sc = ax.scatter(np.log10(results_df['g_bar']), np.log10(g_obs),
                    c=np.log10(results_df['a_min_local']),
                    cmap=CMAP_ACC, s=2, alpha=0.25, vmin=-11.5, vmax=-9.0)

    gb  = np.logspace(-14, -8, 300)
    a_m = float(results_df['a_min_local'].median())
    ax.plot(np.log10(gb), np.log10(gb * np.sqrt(1 + a_m/gb)),
            color=COLS['hm'], lw=2.5,
            label=f'HM (median a_min={a_m:.1e})', zorder=5)
    ax.plot(np.log10(gb), np.log10(gb),
            color='#888', lw=1, ls=':', label='Newton', zorder=4)
    ax.axvline(np.log10(a_m), color='#f0c040', lw=0.8, ls='--', alpha=0.5)

    cb = plt.colorbar(sc, ax=ax, pad=0.02, shrink=0.85)
    cb.set_label('log₁₀(a_min_local)  [m s⁻²]', color='#b0b0a8', fontsize=8)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color='#808078', fontsize=7)

    style_ax(ax, 'Centripetal acceleration plane',
             'log₁₀(g_bar)  [m s⁻²]', 'log₁₀(g_obs)  [m s⁻²]')
    ax.legend(fontsize=8, facecolor=PANEL, edgecolor='#444',
              labelcolor='#b0b0a8')

    # ── Model comparison bar ──────────────────────────────────────────────
    ax = axes[1]
    models = [
        ('Newton\n(0 params)',  results_df['res_V_newton'], COLS['newton']),
        ('RAR\n(1 param)',      results_df['res_V_rar'],    COLS['rar']),
        ('HM ★\n(0 params)',   results_df['res_V_HM'],     COLS['hm']),
    ]
    xs = np.arange(len(models))
    bars = ax.bar(xs,
                  [r.abs().mean() for _, r, _ in models],
                  color=[c for _, _, c in models],
                  alpha=0.9, width=0.55)
    bars[-1].set_edgecolor('#ffffff'); bars[-1].set_linewidth(2.5)

    for bar, (_, res, _) in zip(bars, models):
        v   = res.abs().mean()
        b   = res.mean()
        w20 = (res.abs() <= 20).mean() * 100
        ax.text(bar.get_x() + bar.get_width()/2, v + 0.4,
                f'{v:.2f}%', ha='center', color='#d0d0c8',
                fontsize=12, fontweight='bold')
        ax.text(bar.get_x() + bar.get_width()/2, v/2,
                f'bias {b:+.1f}%\n≤20%: {w20:.0f}%',
                ha='center', va='center', color='#202020',
                fontsize=8, fontweight='bold')

    style_ax(ax, f'Model comparison — {n_gal} galaxies, {n_pts} rings',
             '', 'Mean |V_pred − V_obs| / V_obs  (%)')
    ax.set_facecolor(PANEL)
    ax.tick_params(colors=AX, labelsize=9)
    for sp in ax.spines.values(): sp.set_edgecolor('#333330')
    ax.grid(True, color='#1e1e1c', lw=0.5, ls='--', axis='y')
    ax.set_xticks(xs)
    ax.set_xticklabels([l for l, _, _ in models], color='#c0c0b8', fontsize=10)
    ax.set_ylim(0, 55)

    plt.tight_layout()
    out = output_dir / 'fig4_overview.png'
    plt.savefig(out, dpi=150, bbox_inches='tight', facecolor=BG)
    plt.close(fig)
    return out


# ── Entry point ───────────────────────────────────────────────────────────

def run(results_rings_csv, btfr_csv, output_dir):
    output_dir = pathlib.Path(output_dir)
    print("  Step 6 — Plots")

    results = pd.read_csv(results_rings_csv)
    btfr    = pd.read_csv(btfr_csv)

    p1 = fig_btfr(btfr, output_dir)
    p2 = fig_light_units(btfr, output_dir)
    p3 = fig_rotcurves(results, output_dir)
    p4 = fig_overview(results, output_dir)

    for p in [p1, p2, p3, p4]:
        print(f"    → {p.name}")

    return [p1, p2, p3, p4]
