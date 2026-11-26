import numpy as np
import pandas as pd
import streamlit as st

import core

ss = st.session_state
ROWS = [  # name, Mg, Zr, vacancy (at.%)
    ('Alloy 1', 2.0, 0.05, 0.0),
    ('Alloy 2', 1.0, 0.5, 0.05),
    ('Target', 4.43, 0.089, 0.0),
    ('Pure Al', 0.0, 0.0, 0.0),
    ('Al-Mg', 4.43, 0.0, 0.0),
    ('Al-Zr', 0.0, 0.089, 0.0),
]
FIELDS = [('mg', 5.0, 0.01, '%.2f'), ('zr', 2.0, 0.001, '%.3f'), ('vac', 0.25, 0.005, '%.3f')]

# values survive page changes: keep a copy and restore widget keys from it
if 'cmp_keep' not in ss:
    ss.cmp_keep = {'cmp_T': 300}
    for i, (_, mg, zr, vac) in enumerate(ROWS):
        ss.cmp_keep.update({f'c{i}_show': True, f'c{i}_mg': mg, f'c{i}_zr': zr, f'c{i}_vac': vac})
for k, v in ss.cmp_keep.items():
    if k not in ss:
        ss[k] = v

# predictions from the current values (widget values are already in session state)
T0 = ss.cmp_T
T = np.unique(np.r_[np.arange(250, 851, 5), T0]).astype(float)
j = int(np.where(T == T0)[0][0])
curves, out = [], {}
for i, (name, *_ ) in enumerate(ROWS):
    if not ss[f'c{i}_show']:
        continue
    mu, sd, half = core.predict(ss[f'c{i}_mg'], ss[f'c{i}_zr'], ss[f'c{i}_vac'], T)
    curves.append(pd.DataFrame({'name': name, 'T_K': T, 'log_D': mu, 'lo': mu - half, 'hi': mu + half, 'dash': False}))
    out[i] = (core.sci(10 ** mu[j]), core.fit_q(T, mu)[0])

left, right = st.columns([1.45, 1], gap='large')

with left:
    widths = [0.35, 1.0, 0.95, 0.95, 0.95, 1.45, 0.75]
    h = st.columns(widths, vertical_alignment='bottom')
    for col, text in zip(h, ['', 'Alloy', 'Mg at.%', 'Zr at.%', 'Vac. at.%', f'D at {T0} K (m²/s)', 'Q (eV)']):
        col.markdown(f'<div class="hdr">{text}</div>', unsafe_allow_html=True)
    for i, (name, *_ ) in enumerate(ROWS):
        c = st.columns(widths, vertical_alignment='center')
        c[0].checkbox('show', key=f'c{i}_show', label_visibility='collapsed')
        c[1].markdown(f'<div class="cell">{name}</div>', unsafe_allow_html=True)
        for col, (f, hi, step, fmt) in zip(c[2:5], FIELDS):
            col.number_input(f, min_value=0.0, max_value=hi, step=step, format=fmt, key=f'c{i}_{f}',
                             label_visibility='collapsed')
        d, q = (out[i][0], f'{out[i][1]:.3f}') if i in out else ('-', '-')
        c[5].markdown(f'<div class="cell">{d}</div>', unsafe_allow_html=True)
        c[6].markdown(f'<div class="cell">{q}</div>', unsafe_allow_html=True)
    s1, s2 = st.columns([2.2, 1], vertical_alignment='bottom')
    s1.slider('Temperature (K)', 250, 850, step=5, key='cmp_T')
    xmode = s2.segmented_control('x-axis', ['1000/T', 'T'], default='1000/T', required=True)

ss.cmp_keep = {k: ss[k] for k in ss.cmp_keep}

with right:
    if not curves:
        st.info('Tick at least one alloy.')
    else:
        st.altair_chart(core.arrhenius(pd.concat(curves), None, T0, xmode, height=380), width='stretch')
