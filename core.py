"""Shared code for the app: loading, unit conversion, predictions, reliability notes and charts."""
import json
import os

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

ART = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'artifacts')
K_B = 8.617333e-5
LN10 = np.log(10)
M = {'Al': 26.9815, 'Mg': 24.305, 'Zr': 91.224}
CELL = 2048                       # lattice sites in one kMC cell
RUN_NOISE = 0.03                  # dex, run-to-run scatter added to the GP band (as in the Task 4 notebook)
Z90 = 1.645

NAVY, BLUE, ORANGE, PURPLE, GREY, GREEN = '#1F2A44', '#2F6690', '#C8702C', '#7A5C99', '#8C8C8C', '#3B7D5A'
SERIES = [BLUE, ORANGE, PURPLE, GREEN, '#B8860B', '#8C564B']
RANGES = {'mg': (0.0, 5.0), 'zr': (0.0, 2.0), 'vac': (0.0, 0.25), 'T': (250, 850)}

PRESETS = {
    'Al-4Mg-0.3Zr (project target)': dict(mg=4.43, zr=0.089, vac=0.0),
    'Al-4Mg, no Zr (5083-like)': dict(mg=4.43, zr=0.0, vac=0.0),
    'Pure Al': dict(mg=0.0, zr=0.0, vac=0.0),
    'Al-0.1Zr': dict(mg=0.0, zr=0.1, vac=0.0),
    'Al-2Mg-0.1Zr with vacancies': dict(mg=2.0, zr=0.1, vac=0.1),
}


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner='Loading the models...')
def models():
    return joblib.load(os.path.join(ART, 'gp_phase2.joblib')), joblib.load(os.path.join(ART, 'phase1_trap_gp.joblib'))


@st.cache_data
def table(name):
    return pd.read_csv(os.path.join(ART, name))


@st.cache_data
def meta():
    with open(os.path.join(ART, 'meta.json')) as f:
        return json.load(f)


# ------------------------------------------------------------------ units
def at_from_wt(mg_wt, zr_wt):
    n = np.array([(100 - mg_wt - zr_wt) / M['Al'], mg_wt / M['Mg'], zr_wt / M['Zr']])
    n = 100 * n / n.sum()
    return float(n[1]), float(n[2])


def wt_from_at(mg_at, zr_at):
    m = np.array([(100 - mg_at - zr_at) * M['Al'], mg_at * M['Mg'], zr_at * M['Zr']])
    m = 100 * m / m.sum()
    return float(m[1]), float(m[2])


def zr_atoms(zr_at):
    return zr_at * CELL / 100


def alloy_name(mg, zr, vac, unit='at.%'):
    if unit == 'wt.%':
        a, b = wt_from_at(mg, zr)
    else:
        a, b = mg, zr
    parts = ['Al']
    if mg > 0:
        parts.append(f'{a:.2f}'.rstrip('0').rstrip('.') + 'Mg')
    if zr > 0:
        parts.append(f'{b:.3f}'.rstrip('0').rstrip('.') + 'Zr')
    name = '-'.join(parts) + f' ({unit})'
    if vac > 0:
        name += f', {vac:g} at.% vacancies'
    return name


# ------------------------------------------------------------------ predictions
def _frame(mg, zr, vac, T):
    T = np.atleast_1d(np.asarray(T, dtype=float))
    return pd.DataFrame({'mg_at': mg, 'zr_at': zr, 'vac_at': vac, 'T_K': T})


def phase2_inputs(r):
    return np.c_[r.mg_at > 0, np.log10(r.mg_at + 0.25), r.zr_at > 0, np.log10(r.zr_at + 0.05),
                 r.vac_at > 0, r.vac_at, 1000 / r.T_K].astype(float)


def predict(mg, zr, vac, T):
    """Final model (Phase 2 GP). Returns log10 D, the GP 1-sigma, and the 90 % half-width incl. run noise."""
    g, _ = models()
    r = _frame(mg, zr, vac, T)
    mu, sd = g['gp'].predict(g['scaler'].transform(phase2_inputs(r)), return_std=True)
    return mu, sd, Z90 * np.sqrt(sd ** 2 + RUN_NOISE ** 2)


def trap_terms(theta, mg, zr, vac, T):
    (lnD0, Em, a0, a1, e0, e1, b0, b1, f0, f1, cV, kV, EV, cZ, kZ, EZ) = theta
    T = np.atleast_1d(np.asarray(T, dtype=float))
    beta = 1 / (K_B * T)
    ln_mg = np.log(mg) if mg > 0 else 0.0
    if mg > 0:
        th_mg = np.exp(b0 + b1 * ln_mg + (f0 + f1 * ln_mg) * beta) if zr > 0 else np.exp(a0 + a1 * ln_mg + (e0 + e1 * ln_mg) * beta)
    else:
        th_mg = np.zeros_like(T)
    th_vac = cV * (vac / 0.05) / (1 + kV * np.exp(-EV * beta))
    th_zr = cZ / (1 + kZ * np.exp(-EZ * beta)) if zr > 0 else np.zeros_like(T)
    lattice = (lnD0 - Em * beta) / LN10
    return {'lattice': lattice, 'Mg': th_mg, 'Vacancy': th_vac, 'Zr': th_zr}


def predict_phase1(mg, zr, vac, T):
    """Phase 1 model (trap formula + GP), defined for Zr = 0 or 0.1 at.% only (Zr is present/absent)."""
    _, p = models()
    r = _frame(mg, zr, vac, T)
    t = trap_terms(p['theta'], mg, zr, vac, r.T_K.values)
    trap = t['lattice'] - np.log10(1 + t['Mg'] + t['Vacancy'] + t['Zr'])
    x = np.c_[r.mg_at > 0, np.log10(r.mg_at + 0.25), r.zr_at > 0, r.vac_at > 0, r.vac_at, 1000 / r.T_K].astype(float)
    corr, sd = p['gp'].predict(p['scaler'].transform(x), return_std=True)
    return trap + corr, sd


def fit_q(T, logD, lo=250, hi=450):
    T = np.asarray(T, dtype=float)
    m = (T >= lo) & (T <= hi)
    slope, icpt = np.polyfit(1 / (K_B * T[m]), np.asarray(logD)[m] * LN10, 1)
    return -slope, icpt / LN10        # Q in eV, log10 D0


# ------------------------------------------------------------------ formatting
_SUP = str.maketrans('-0123456789', '⁻⁰¹²³⁴⁵⁶⁷⁸⁹')


def sci(x, digits=2):
    e = int(np.floor(np.log10(x)))
    return f'{x / 10 ** e:.{digits}f} × 10{str(e).translate(_SUP)}'


def num(x, digits=2):
    """Number with a proper minus sign."""
    return f'{x:.{digits}f}'.replace('-', '−')


def stat(label, value, sub):
    return f'<div class="stat"><div class="k">{label}</div><div class="v">{value}</div><div class="s">{sub}</div></div>'


def sci_md(x, digits=2):
    e = int(np.floor(np.log10(x)))
    return f'{x / 10 ** e:.{digits}f}&nbsp;×&nbsp;10<sup>{str(e).replace("-", "&#8209;")}</sup>'


def length(m):
    for unit, f in [('km', 1e3), ('m', 1), ('mm', 1e-3), ('µm', 1e-6), ('nm', 1e-9)]:
        if m >= f:
            return f'{m / f:.3g} {unit}'
    return f'{m / 1e-10:.3g} Å'


def duration(s):
    for unit, f in [('years', 3.156e7), ('days', 86400), ('hours', 3600), ('minutes', 60), ('s', 1)]:
        if s >= f:
            return f'{s / f:.3g} {unit}'
    return f'{s:.2g} s'


def percent_from_dex(d):
    return (10 ** d - 1) * 100


# ------------------------------------------------------------------ reliability
def blind_error(mg, zr):
    """Typical blind-test error of the final model for alloys like this one."""
    b = table('blind_test.csv')
    if zr == 0 and mg == 0:
        return None, ('No blind-test runs without Mg or Zr. With these alloys hidden during testing, the GP '
                      'missed them by about 0.35 dex; the hop-based route did better (0.22 dex).')
    levels = np.array(sorted(b.zr_at.unique()))
    err = {z: float(np.sqrt(((d.pred_gp - d.log_D) ** 2).mean())) for z, d in b.groupby('zr_at')}
    count = b.groupby('zr_at').size()
    if zr in err:
        near = [zr]
    elif zr > levels.max():
        near = [levels.max()]
    else:
        near = [levels[levels < zr].max(), levels[levels > zr].min()]
    vals = [err[z] for z in near]
    where = ' and '.join('without Zr' if z == 0 else f'{z:g} at.% Zr' for z in near)
    n = int(sum(count[z] for z in near))
    return (min(vals), max(vals)), f'Blind-test error of the final model at {where} ({n} unseen runs).'


def notes(mg, zr, vac, T):
    """Reliability notes for one prediction: list of (kind, title, text); kind in ok / caution / warn / info."""
    out = []
    caged = (zr > 0 and T <= 400) or (vac > 0 and T <= 550)
    if zr == 0 and vac == 0:
        out.append(('ok', 'Steady-state diffusion coefficient',
                    'No Zr and no vacancies: hydrogen keeps moving for the whole kMC run, so this is a true '
                    'diffusion coefficient within the simulation\'s barrier model.'))
    elif caged:
        out.append(('warn', 'Run-length value (upper bound)',
                    'With Zr or vacancies at this temperature, a trapped hydrogen atom rarely escapes within the '
                    '3,000-hop kMC run. The value is what such a run reports; the long-time D is lower.'))
    else:
        out.append(('caution', 'Partly run-length dependent',
                    'Hydrogen escapes Zr or vacancy traps only a few to tens of times per run at this temperature, '
                    'so the reported D still depends somewhat on the run length.'))
    n = zr_atoms(zr)
    if 0 < n < 1.5:
        out.append(('warn', f'About {n:.1f} Zr atoms in the simulated cell',
                    'Every training alloy with Zr had at least two Zr atoms in the 2,048-site cell. In the blind test, '
                    'a single Zr atom (0.05 at.%) was the hardest case (0.12 dex).'))
    elif 1.5 <= n < 2:
        out.append(('caution', f'About {n:.1f} Zr atoms in the simulated cell',
                    'Between the one-atom (0.05 at.%) and two-atom (0.1 at.%) levels; the model interpolates between them.'))
    if mg > 0 and zr > 0:
        out.append(('info', 'Mg and Zr are coupled in this kMC',
                    'Any Zr switches the lattice-wide trap constant alpha from 0.58 to 1.19, which deepens every Mg '
                    'trap by about 0.12 eV. Much of the drop in D from Zr comes from this switch.'))
    if zr > 0:
        out.append(('info', 'Single Zr atoms, not Al3Zr particles',
                    'The kMC places Zr as dissolved single atoms. In real alloys Zr above about 0.02 at.% forms Al3Zr '
                    'precipitates (Knipling et al. 2007), which this model does not describe.'))
    return out


def render_notes(items):
    colors = {'ok': GREEN, 'caution': '#B8860B', 'warn': ORANGE, 'info': BLUE}
    labels = {'ok': 'Reliable', 'caution': 'Caution', 'warn': 'Read with care', 'info': 'Note'}
    for kind, title, text in items:
        st.markdown(
            f'<div class="note" style="border-left-color:{colors[kind]}">'
            f'<div class="note-tag" style="color:{colors[kind]}">{labels[kind]}</div>'
            f'<div class="note-title">{title}</div><div class="note-text">{text}</div></div>',
            unsafe_allow_html=True)


def nearest_runs(mg, zr, vac, k=6):
    """kMC runs (training grid and blind test) closest in composition, averaged over seeds."""
    tr = table('runs_train.csv').assign(source='training')
    b = table('blind_test.csv').groupby(['mg_at', 'zr_at', 'vac_at', 'T_K'], as_index=False).log_D.mean().assign(source='blind test')
    allr = pd.concat([tr[['mg_at', 'zr_at', 'vac_at', 'T_K', 'log_D', 'source']], b])
    comp = allr.groupby(['mg_at', 'zr_at', 'vac_at', 'source'], as_index=False).size()
    comp['dist'] = np.sqrt(((comp.mg_at - mg) / 5) ** 2 + ((np.log10(comp.zr_at + 0.05) - np.log10(zr + 0.05)) / 1.6) ** 2
                           + ((comp.vac_at - vac) / 0.25) ** 2)
    return comp.nsmallest(k, 'dist'), allr


# ------------------------------------------------------------------ charts
def base_theme():
    return {'config': {'font': 'Segoe UI, sans-serif',
                       'axis': {'labelFontSize': 12, 'titleFontSize': 13, 'titleFontWeight': 'normal',
                                'gridColor': '#E6E8EC', 'domainColor': '#9AA0A8', 'tickColor': '#9AA0A8',
                                'labelColor': '#333', 'titleColor': '#333'},
                       'legend': {'labelFontSize': 12, 'titleFontSize': 12, 'orient': 'top', 'title': None},
                       'view': {'stroke': None}}}


def arrhenius(curves, points=None, marker_T=None, xmode='1000/T', height=420):
    """curves: name, T_K, log_D, lo, hi, dash(bool). points: name, T_K, log_D, source."""
    c = curves.copy()
    c['x'] = 1000 / c.T_K if xmode == '1000/T' else c.T_K
    xt = '1000 / T  (1/K)' if xmode == '1000/T' else 'Temperature (K)'
    names = list(dict.fromkeys(c.name))
    color = alt.Color('name:N', scale=alt.Scale(domain=names, range=SERIES[:len(names)]),
                      legend=alt.Legend(title=None, symbolOpacity=1, symbolType='stroke', symbolStrokeWidth=3, columns=3))
    x = alt.X('x:Q', title=xt, scale=alt.Scale(zero=False, nice=False))
    y = alt.Y('log_D:Q', title='log10 D  (m²/s)', scale=alt.Scale(zero=False))
    tip = [alt.Tooltip('name:N', title='Alloy'), alt.Tooltip('T_K:Q', title='T (K)', format='.0f'),
           alt.Tooltip('log_D:Q', title='log10 D', format='.2f'), alt.Tooltip('lo:Q', title='90 % low', format='.2f'),
           alt.Tooltip('hi:Q', title='90 % high', format='.2f')]
    band = alt.Chart(c).mark_area(opacity=0.18).encode(x=x, y='lo:Q', y2='hi:Q', color=color)
    line = alt.Chart(c).mark_line(strokeWidth=2.6).encode(
        x=x, y=y, color=color, strokeDash=alt.StrokeDash('dash:N', scale=alt.Scale(domain=[False, True], range=[[1, 0], [6, 4]]), legend=None))
    # every 4th point carries the tooltip (a hover selection layer froze the browser, so none is used)
    pts = alt.Chart(c.iloc[::4]).mark_circle(size=70, opacity=0.001).encode(x=x, y=y, color=color, tooltip=tip)
    layers = [line, band, pts]       # line first so the legend shows line symbols
    if points is not None and len(points):
        p = points.copy()
        p['x'] = 1000 / p.T_K if xmode == '1000/T' else p.T_K
        layers.append(alt.Chart(p).mark_point(size=55, strokeWidth=1.6, color=NAVY).encode(
            x='x:Q', y='log_D:Q', shape=alt.Shape('source:N', scale=alt.Scale(domain=['training', 'blind test'], range=['circle', 'diamond']),
                                                  legend=alt.Legend(title='kMC runs', orient='bottom')),
            tooltip=[alt.Tooltip('source:N', title='kMC run'), alt.Tooltip('T_K:Q', title='T (K)'),
                     alt.Tooltip('log_D:Q', title='log10 D (seed mean)', format='.2f')]))
    if marker_T is not None:
        mx = 1000 / marker_T if xmode == '1000/T' else marker_T
        layers.append(alt.Chart(pd.DataFrame({'x': [mx]})).mark_rule(color=NAVY, strokeDash=[2, 3]).encode(x='x:Q'))
    return alt.layer(*layers).properties(height=height, **base_theme())


def styles():
    st.markdown("""
<style>
  .block-container {padding-top: 3.2rem; padding-bottom: 1rem; max-width: 1280px;}
  h4 {margin-bottom: 0.2rem;}
  .res-head {color:#5A6270; font-size:0.9rem; margin-bottom:0.3rem;}
  .stats {display:grid; grid-template-columns: repeat(4, 1fr); border:1px solid #E1E4E8; border-radius:8px;
          margin-bottom:0.5rem; background:#FAFBFC;}
  .stat {padding:0.55rem 0.9rem; border-left:1px solid #E1E4E8;}
  .stat:first-child {border-left:none;}
  .stat .k {font-size:0.78rem; color:#6B7280;}
  .stat .v {font-size:1.08rem; color:#1F2A44; font-weight:600; margin:0.1rem 0;}
  .stat .s {font-size:0.78rem; color:#6B7280;}
  .hdr {font-size:0.8rem; color:#6B7280; font-weight:600; padding-bottom:0.1rem;}
  .cell {font-size:0.92rem; line-height:1.2; color:#222;}
  div[data-testid="stMarkdownContainer"] table {width: 100%; font-size: 0.95rem;}
  div[data-testid="stMarkdownContainer"] th {text-align: left; font-weight: 600;}
  h1 {font-weight: 600; letter-spacing: -0.01em; color: #1F2A44;}
  h2, h3 {color: #1F2A44; font-weight: 600;}
  .subtitle {color:#5A6270; font-size:1.02rem; margin-top:-0.6rem; margin-bottom:1.2rem;}
  .alloy {font-size:1.05rem; color:#1F2A44; margin-bottom:0.6rem;}
  .alloy span {color:#5A6270;}
  .note {border-left: 4px solid; background: #F7F8FA; padding: 0.55rem 0.8rem; margin-bottom: 0.55rem; border-radius: 0 6px 6px 0;}
  .note-tag {font-size: 0.72rem; font-weight: 700; text-transform: uppercase; letter-spacing: 0.06em;}
  .note-title {font-weight: 600; color: #1F2A44; margin: 0.05rem 0 0.15rem;}
  .note-text {font-size: 0.9rem; color: #3A4150; line-height: 1.4;}
  .big {font-size: 1.7rem; font-weight: 600; color: #1F2A44; line-height: 1.15;}
  .big sup {font-size: 0.6em;}
  .big-sub {color:#5A6270; font-size:0.92rem;}
  div[data-testid="stMetricValue"] {font-size: 1.55rem;}
  .small {font-size:0.85rem; color:#5A6270;}
</style>""", unsafe_allow_html=True)
