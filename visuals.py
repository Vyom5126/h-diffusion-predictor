"""Pictures for the app, drawn as SVG (no downloads): header banner, alloy lattice, H hop animation."""
import base64

import numpy as np

C30, S30 = np.cos(np.pi / 6), 0.5

# sphere colours: (highlight, body, edge)
COL = {
    'Al': ('#F4F6F8', '#A7AEB8', '#6E7681'),
    'Mg': ('#E4CCFA', '#9B64D6', '#5E3592'),
    'Zr': ('#FFF1B8', '#E0A82A', '#94690C'),
    'H': ('#FFC4C4', '#E5322D', '#9B1512'),
}
RADIUS = {'Al': 0.64, 'Mg': 0.71, 'Zr': 0.71, 'H': 0.3}   # Mg and Zr atoms are larger than Al


def _uri(svg):
    return 'data:image/svg+xml;base64,' + base64.b64encode(svg.encode()).decode()


def img(svg, style=''):
    return f'<img src="{_uri(svg)}" style="{style}"/>'


def _grad_defs(prefix=''):
    out = []
    for k, (hi, body, edge) in COL.items():
        out.append(f'<radialGradient id="{prefix}g{k}" cx="35%" cy="30%" r="70%">'
                   f'<stop offset="0" stop-color="{hi}"/><stop offset="0.55" stop-color="{body}"/>'
                   f'<stop offset="1" stop-color="{edge}"/></radialGradient>')
    return ''.join(out)


def _iso(i, j, k):
    return (i - j) * C30, (i + j) * S30 - k


def count_shown(c_at, n_sites):
    """Atoms shown for a concentration (at.%): proportional, at least one when non-zero."""
    return 0 if c_at <= 0 else max(1, int(round(c_at / 100 * n_sites)))


def lattice(mg, zr, vac, n=12, n_h=9, seed=11, dark=False):
    """FCC block (n/2 cells per side). Solutes sit at random on the visible surface sites, in the
    chosen fraction; the random order is fixed so raising a concentration only adds atoms."""
    rng = np.random.default_rng(seed)
    sites = [(i, j, k) for i in range(n + 1) for j in range(n + 1) for k in range(n + 1)
             if (i + j + k) % 2 == 0 and max(i, j, k) >= n - 1]
    surf = [s for s in sites if max(s) == n]
    holes = [(i, j, k) for i in range(n + 1) for j in range(n + 1) for k in range(n + 1)
             if (i + j + k) % 2 == 1 and max(i, j, k) == n]          # octahedral sites on the faces
    order = {sp: rng.permutation(len(surf)) for sp in ('Zr', 'Mg', 'vac')}
    h_pick = rng.permutation(len(holes))[:n_h]

    kind = {s: 'Al' for s in sites}
    counts = {}
    for sp, c in (('Zr', zr), ('Mg', mg), ('vac', vac)):
        want, got = count_shown(c, len(surf)), 0
        for idx in order[sp]:
            if got >= want:
                break
            if kind[surf[idx]] == 'Al':
                kind[surf[idx]] = sp
                got += 1
        counts[sp] = got

    p = 'd' if dark else 'l'
    stroke = 'rgba(0,0,0,0.25)' if not dark else 'rgba(0,0,0,0.4)'
    body = []
    for s in sorted(sites, key=sum):
        x, y = _iso(*s)
        sp = kind[s]
        if sp == 'vac':
            body.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="0.5" fill="none" stroke="#2F6FDE" '
                        f'stroke-width="0.09" stroke-dasharray="0.18 0.12"/>')
            continue
        op = ' opacity="0.55"' if dark and sp == 'Al' else ''
        body.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{RADIUS[sp]}" fill="url(#{p}g{sp})" '
                    f'stroke="{stroke}" stroke-width="0.04"{op}/>')
    for idx in h_pick:
        x, y = _iso(*holes[idx])
        if dark:
            body.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="0.9" fill="#7FC4FF" opacity="0.35"/>')
        body.append(f'<circle cx="{x:.3f}" cy="{y:.3f}" r="{RADIUS["H"]}" fill="url(#{p}gH)" '
                    f'stroke="{stroke}" stroke-width="0.03"/>')

    w, top, bot = n * C30 + 1, -n - 1, n + 1
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{-w:.2f} {top:.2f} {2 * w:.2f} {bot - top:.2f}">'
           f'<defs>{_grad_defs(p)}</defs>{"".join(body)}</svg>')
    return svg, counts, len(surf)


# ---------------------------------------------------------------- hop animation (one FCC cell)
def _rot(p, az=np.radians(28), el=np.radians(22)):
    x, y, z = np.asarray(p, float) - 0.5
    x, y = x * np.cos(az) - y * np.sin(az), x * np.sin(az) + y * np.cos(az)
    y, z = y * np.cos(el) - z * np.sin(el), y * np.sin(el) + z * np.cos(el)
    return x, -z, y      # screen x, screen y, depth (larger = further away)


def hop_animation():
    s = 100
    corners = [(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)]
    faces = [(0.5, 0.5, 0), (0.5, 0.5, 1), (0.5, 0, 0.5), (0.5, 1, 0.5), (0, 0.5, 0.5), (1, 0.5, 0.5)]
    octa = [(0.5, 0.5, 0.5)] + [p for p in {tuple(0.5 if t == ax else v for t, v in enumerate(c))
                                             for ax in range(3) for c in corners}]   # body centre + 12 edge centres
    tetra = [(a, b, c) for a in (0.25, 0.75) for b in (0.25, 0.75) for c in (0.25, 0.75)]
    path = [(0.25, 0.25, 0.25), (0.5, 0.5, 0.5), (0.75, 0.75, 0.25), (1, 0.5, 0),
            (0.75, 0.25, 0.25), (0.5, 0, 0), (0.25, 0.25, 0.25)]

    def xy(p):
        x, y, _ = _rot(p)
        return x * s, y * s

    el = []
    for a in corners:                                   # cube edges
        for b in corners:
            if a < b and sum(u != v for u, v in zip(a, b)) == 1:
                (x1, y1), (x2, y2) = xy(a), xy(b)
                el.append(f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="#9AA3AF" stroke-width="1"/>')
    atoms = [(p, 'Al') for p in corners + faces] + [(p, 'O') for p in octa] + [(p, 'T') for p in tetra]
    for p, kind in sorted(atoms, key=lambda a: -_rot(a[0])[2]):
        x, y = xy(p)
        if kind == 'Al':
            el.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="9.5" fill="url(#hgAl)" stroke="rgba(0,0,0,0.25)" '
                      f'stroke-width="0.6" opacity="0.6"/>')
        elif kind == 'O':
            el.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#2F6FDE"/>')
        else:
            el.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.2" fill="#fff" stroke="#E07B00" stroke-width="1.6"/>')

    pts = [xy(p) for p in path]
    d = 'M ' + ' L '.join(f'{x:.2f} {y:.2f}' for x, y in pts)
    el.append(f'<path d="{d}" fill="none" stroke="#1F9E89" stroke-width="2" stroke-dasharray="4 2.5"/>')
    for p, (x, y) in zip(path[:-1], pts[:-1]):
        lab = 'T' if 0.25 in p or 0.75 in p else 'O'
        el.append(f'<text x="{x + 6:.1f}" y="{y - 5:.1f}" font-size="10" font-weight="bold" font-family="Arial" fill="#1F2A44">{lab}</text>')

    seg = np.hypot(*np.diff(np.array(pts), axis=0).T)
    frac = np.r_[0, np.cumsum(seg)] / seg.sum()
    move, t = 0.3, 0.0
    times, kp = [0.0], [0.0]
    for h in range(len(seg)):
        at_t = 0.25 in path[h] or 0.75 in path[h]
        t += 1.3 if at_t else 0.12          # H waits ~12x longer on a T site than on an O site
        times += [t, t + move]
        t += move
        kp += [frac[h], frac[h + 1]]
    total = times[-1]
    kt = ';'.join(f'{t / total:.4f}' for t in times)
    kpts = ';'.join(f'{f:.4f}' for f in kp)
    el.append(f'<g><circle r="9" fill="#E5322D" opacity="0.18"/><circle r="5.5" fill="url(#hgH)" stroke="#9B1512" stroke-width="0.6"/>'
              f'<animateMotion dur="{total:.2f}s" repeatCount="indefinite" calcMode="linear" '
              f'keyTimes="{kt}" keyPoints="{kpts}" path="{d}"/></g>')
    xs = [xy(p)[0] for p in corners]
    ys = [xy(p)[1] for p in corners]
    x0, x1, y0, y1 = min(xs) - 16, max(xs) + 16, min(ys) - 16, max(ys) + 16
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{x0:.1f} {y0:.1f} {x1 - x0:.1f} {y1 - y0:.1f}">'
            f'<defs>{_grad_defs("h")}</defs>{"".join(el)}</svg>')


# ---------------------------------------------------------------- banner
def _network():
    """Ball-and-stick lattice with glowing H atoms for the right side of the banner."""
    pts = np.array([(i, j, k) for i in range(6) for j in range(3) for k in range(3)], float)
    c = pts - pts.mean(0)
    az, el = np.radians(-32), np.radians(24)
    x = c[:, 0] * np.cos(az) - c[:, 1] * np.sin(az)
    y = c[:, 0] * np.sin(az) + c[:, 1] * np.cos(az)
    y, z = y * np.cos(el) - c[:, 2] * np.sin(el), y * np.sin(el) + c[:, 2] * np.cos(el)
    f = 7 / (7 + y)                                   # perspective: y is depth here
    X, Y = 300 + 105 * x * f, 50 - 105 * z * f
    R = 13 * f
    idx = {tuple(p): n for n, p in enumerate(pts)}
    out = ['<defs><radialGradient id="ba" cx="35%" cy="30%" r="70%"><stop offset="0" stop-color="#F2F5FA"/>'
           '<stop offset="0.5" stop-color="#8A97AB"/><stop offset="1" stop-color="#2B3850"/></radialGradient>'
           '<radialGradient id="bh" cx="40%" cy="35%" r="70%"><stop offset="0" stop-color="#7FD3FF"/>'
           '<stop offset="1" stop-color="#1667C9"/></radialGradient>'
           '<filter id="bl1"><feGaussianBlur stdDeviation="1.6"/></filter>'
           '<filter id="bl2"><feGaussianBlur stdDeviation="4"/></filter></defs>']
    order = np.argsort(-y)                             # far first
    far = y > 0.9
    for n in order:
        for d in ((1, 0, 0), (0, 1, 0), (0, 0, 1)):
            m = idx.get(tuple(pts[n] + d))
            if m is None:
                continue
            blur = ' filter="url(#bl1)"' if far[n] and far[m] else ''
            out.append(f'<line x1="{X[n]:.1f}" y1="{Y[n]:.1f}" x2="{X[m]:.1f}" y2="{Y[m]:.1f}" stroke="#8FA1BA" '
                       f'stroke-opacity="{0.35 + 0.3 * f[n] - 0.25:.2f}" stroke-width="{2.6 * f[n]:.1f}"{blur}/>')
    for n in order:
        blur = ' filter="url(#bl1)"' if far[n] else ''
        out.append(f'<circle cx="{X[n]:.1f}" cy="{Y[n]:.1f}" r="{R[n]:.1f}" fill="url(#ba)"{blur}/>')
    for a_, b_ in (((1, 2, 1), (2, 2, 1)), ((3, 0, 1), (3, 0, 2)), ((4, 1, 1), (5, 1, 1))):   # H between neighbours
        n, m = idx[a_], idx[b_]
        hx, hy, r = (X[n] + X[m]) / 2, (Y[n] + Y[m]) / 2, 11 * (f[n] + f[m]) / 2
        out.append(f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{r * 1.9:.1f}" fill="#3BB2FF" opacity="0.55" filter="url(#bl2)"/>'
                   f'<circle cx="{hx:.1f}" cy="{hy:.1f}" r="{r:.1f}" fill="url(#bh)" stroke="#BFE8FF" stroke-width="1.6"/>'
                   f'<text x="{hx:.1f}" y="{hy + r * 0.42:.1f}" text-anchor="middle" font-family="Arial" font-weight="bold" '
                   f'font-size="{r * 1.15:.1f}" fill="#FFFFFF">H</text>')
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="40 -30 540 150">{"".join(out)}</svg>'


def banner():
    tiles = ''.join(
        f'<div class="el"><div class="sym">{sym}</div><div class="z">{z}</div><div class="nm">{nm}</div></div>'
        for sym, z, nm in (('Al', 13, 'Aluminium'), ('Mg', 12, 'Magnesium'), ('Zr', 40, 'Zirconium')))
    return (f'<div class="banner"><div class="tiles">{tiles}</div><div class="bline"></div>'
            '<div><div class="btitle">Hydrogen Diffusion in Al-Mg-Zr Alloys</div>'
            '<div class="bsub">Predict diffusion coefficient, activation energy and diffusion distance</div></div>'
            f'<div class="deco">{img(_network(), "height:100%")}</div></div>')


CSS = """
  header[data-testid="stHeader"] {display:none;}
  .block-container {padding-top: 0.8rem !important;}
  div[data-testid="stElementContainer"]:has(div[data-testid="stMarkdownContainer"] > style) {display:none;}
  .banner {position:relative; overflow:hidden; display:flex; align-items:center; gap:22px; height:88px;
           padding:0 26px; border-radius:6px; color:#fff; margin-bottom:14px;
           background:linear-gradient(90deg,#0B2B5A 0%,#0D3466 60%,#0B2C58 100%);}
  .banner .tiles {display:flex; gap:12px; z-index:1;}
  .banner .el {width:54px; height:56px; border:1.5px solid rgba(140,190,255,0.75); border-radius:5px;
               background:rgba(30,80,150,0.35); text-align:center; line-height:1; padding-top:6px; box-sizing:border-box;}
  .banner .el .sym {font-size:1.35rem; font-weight:700;}
  .banner .el .z {font-size:0.55rem; opacity:0.85; margin-top:2px;}
  .banner .el .nm {font-size:0.52rem; opacity:0.85; margin-top:2px;}
  .banner .bline {width:1.5px; height:58px; background:rgba(255,255,255,0.45); z-index:1;}
  .banner .btitle {font-size:1.65rem; font-weight:700; z-index:1; position:relative;}
  .banner .bsub {font-size:0.92rem; opacity:0.9; margin-top:3px; position:relative;}
  .banner .deco {position:absolute; right:0; top:0; height:100%;
                 -webkit-mask-image:linear-gradient(90deg,transparent 0%,#000 30%);
                 mask-image:linear-gradient(90deg,transparent 0%,#000 30%);}
  .viz {display:flex; align-items:center; gap:10px; border:1px solid #E1E4E8; border-radius:8px;
        padding:6px 10px; margin-bottom:0.45rem; background:#FFFFFF;}
  .viz .t {font-size:0.8rem; font-weight:600; color:#1F2A44; margin-bottom:4px;}
  .legend {font-size:0.8rem; color:#374151; line-height:1.6; white-space:nowrap;}
  .legend .dot {display:inline-block; width:11px; height:11px; border-radius:50%; margin-right:6px;
                vertical-align:-1px;}
  .legend .c {color:#6B7280; margin-left:4px;}
  .viz .cap {font-size:0.78rem; color:#4B5563; line-height:1.45;}
"""


def dot(sp):
    if sp == 'vac':
        return '<span class="dot" style="border:1.5px dashed #2F6FDE; width:9px; height:9px"></span>'
    hi, body, edge = COL[sp]
    return f'<span class="dot" style="background:radial-gradient(circle at 35% 30%,{hi},{body} 55%,{edge})"></span>'
