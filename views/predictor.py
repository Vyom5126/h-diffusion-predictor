import numpy as np
import pandas as pd
import streamlit as st

import core
import visuals

ss = st.session_state
LIM_WT = {'mg': core.wt_from_at(5.0, 0)[0], 'zr': core.wt_from_at(0, 2.0)[1]}


# ------------------------------------------------------------------ state
def _to_inputs():
    if ss.unit == 'wt.%':
        ss.mg_in, ss.zr_in = (round(v, 3) for v in core.wt_from_at(ss.mg, ss.zr))
    else:
        ss.mg_in, ss.zr_in = round(ss.mg, 3), round(ss.zr, 3)
    ss.vac_in = ss.vac


def _from_inputs():
    if ss.unit == 'wt.%':
        mg, zr = core.at_from_wt(ss.mg_in, ss.zr_in)
    else:
        mg, zr = ss.mg_in, ss.zr_in
    ss.mg = float(np.clip(mg, *core.RANGES['mg']))
    ss.zr = float(np.clip(zr, *core.RANGES['zr']))
    ss.vac = ss.vac_in
    ss.preset = 'Custom'


def _apply_preset():
    if ss.preset in core.PRESETS:
        p = core.PRESETS[ss.preset]
        ss.mg, ss.zr, ss.vac = p['mg'], p['zr'], p['vac']
        _to_inputs()


if 'mg' not in ss:
    ss.mg, ss.zr, ss.vac = 4.43, 0.089, 0.0
    ss.keep = {'unit': 'at.%', 'preset': 'Al-4Mg-0.3Zr (project target)', 'T_sel': 300}
# widget values are dropped when another page is shown; restore them from the kept copy
for k, v in ss.keep.items():
    if k not in ss:
        ss[k] = v
if 'mg_in' not in ss:
    _to_inputs()

# ------------------------------------------------------------------ layout: inputs left, results right
left, right = st.columns([1, 3.3], gap='medium')

with left:
    st.selectbox('Alloy', list(core.PRESETS) + ['Custom'], key='preset', on_change=_apply_preset)
    st.segmented_control('Units', ['at.%', 'wt.%'], key='unit', required=True, on_change=_to_inputs)
    u = ss.unit
    mg_max = round(LIM_WT['mg'], 2) if u == 'wt.%' else 5.0
    zr_max = round(LIM_WT['zr'], 2) if u == 'wt.%' else 2.0
    st.slider(f'Mg ({u})', 0.0, mg_max, step=0.01, key='mg_in', on_change=_from_inputs, format='%.2f')
    st.slider(f'Zr ({u})', 0.0, zr_max, step=0.001, key='zr_in', on_change=_from_inputs, format='%.3f')
    st.slider('Vacancies (at.%)', 0.0, 0.25, step=0.005, key='vac_in', on_change=_from_inputs, format='%.3f')
    st.slider('Temperature (K)', 250, 850, step=5, key='T_sel')

ss.keep = {'unit': ss.unit, 'preset': ss.preset, 'T_sel': ss.T_sel}
mg, zr, vac, T0 = ss.mg, ss.zr, ss.vac, ss.T_sel

T = np.unique(np.r_[np.arange(250, 851, 5), T0]).astype(float)
mu, sd, half = core.predict(mg, zr, vac, T)
i0 = int(np.where(T == T0)[0][0])
logD, h0 = mu[i0], half[i0]
D = 10 ** logD
Q, _ = core.fit_q(T, mu)

with right:
    st.markdown(
        '<div class="stats">'
        + core.stat('Diffusion coefficient', f'{core.sci(D)} m²/s', f'at {T0} K')
        + core.stat('log₁₀ D', core.num(logD), f'90 %: {core.num(logD - h0)} to {core.num(logD + h0)}')
        + core.stat('Activation energy', f'{Q:.3f} eV', f'{Q * 96.485:.1f} kJ/mol, 250-450 K')
        + core.stat('Diffusion distance', f'{core.length(np.sqrt(D * 86400))} per day', f'{core.length(np.sqrt(D * 3.156e7))} per year')
        + '</div>', unsafe_allow_html=True)

    vis, plot = st.columns([1.2, 1.6], gap='medium')
    with vis:
        svg, n, n_surf = visuals.lattice(mg, zr, vac)
        legend = ''.join(f'<div>{visuals.dot(sp)}{lab}<span class="c">{c}</span></div>' for sp, lab, c in (
            ('Al', 'Al', f'{100 - mg - zr - vac:.2f} at.%'), ('Mg', 'Mg', f'{mg:.2f} at.%'),
            ('Zr', 'Zr', f'{zr:.3f} at.%'), ('vac', 'Vacancy', f'{vac:.3f} at.%'), ('H', 'H', 'in the gaps')))
        st.markdown(
            f'<div class="viz">{visuals.img(svg, "height:178px")}<div><div class="t">Alloy lattice (FCC Al)</div>'
            f'<div class="legend">{legend}</div><div class="cap" style="margin-top:3px">'
            f'{n_surf} surface sites:<br>{n["Mg"]} Mg, {n["Zr"]} Zr, {n["vac"]} vacancy</div></div></div>'
            f'<div class="viz">{visuals.img(visuals.hop_animation(), "height:128px")}<div><div class="t">How H moves</div>'
            '<div class="cap">H always jumps T to O to T between gaps in the Al lattice: tetrahedral (T, orange ring) '
            'and octahedral (O, blue). It waits about 12× longer on a T site. Sites next to Mg, Zr or a vacancy '
            'trap H, so D drops.'
            '</div></div></div>', unsafe_allow_html=True)
    with plot:
        o1, o2, o3 = st.columns([1.15, 1.45, 1.2], vertical_alignment='center')
        xmode = o1.segmented_control('x-axis', ['1000/T', 'T'], default='1000/T', required=True, label_visibility='collapsed')
        show_ref = o2.toggle('Compare with no Zr', value=False, disabled=zr == 0)
        curves = [pd.DataFrame({'name': 'This alloy', 'T_K': T, 'log_D': mu, 'lo': mu - half, 'hi': mu + half, 'dash': False})]
        if show_ref and zr > 0:
            m0, _, h_0 = core.predict(mg, 0, vac, T)
            curves.append(pd.DataFrame({'name': 'Without Zr', 'T_K': T, 'log_D': m0, 'lo': m0 - h_0, 'hi': m0 + h_0, 'dash': True}))
        out = pd.DataFrame({'T_K': T, 'log10_D_m2_s': mu.round(4), 'D_m2_s': 10 ** mu,
                            'band90_low': (mu - half).round(4), 'band90_high': (mu + half).round(4)})
        o3.download_button('Download CSV', out.to_csv(index=False),
                           file_name=f'D_Mg{mg:.2f}_Zr{zr:.3f}_vac{vac:.3f}.csv', mime='text/csv')
        st.altair_chart(core.arrhenius(pd.concat(curves), None, T0, xmode, height=345), width='stretch')
