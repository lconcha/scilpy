# -*- coding: utf-8 -*-
"""
Figures of a gradient sampling scheme: directions drawn on concentric spheres
(one per shell, radius proportional to q = sqrt(b)), colored by order of
acquisition, with the largest angular gap of each shell.

Only numpy and matplotlib are used. The HTML figure is a single
self-contained file (plain JavaScript, no external library or network
access needed to view it).
"""

import json

import numpy as np

from scilpy.gradients.utils import compute_max_angular_gap

_SHELL_MARKERS = ['circle', 'diamond', 'square', 'triangle']
_MPL_MARKERS = {'circle': 'o', 'diamond': 'D', 'square': 's',
                'triangle': '^'}


def _turbo_hex(values, vmin, vmax):
    """Turbo colormap (from matplotlib) as hex strings."""
    from matplotlib import colormaps
    from matplotlib.colors import to_hex
    cmap = colormaps['turbo']
    span = max(vmax - vmin, 1)
    return [to_hex(cmap((v - vmin) / span)) for v in values]


def _prepare_sampling_data(bvecs, shell_idx, bvals):
    """
    Collect everything both figures need, for the diffusion-weighted volumes
    (shell_idx != -1), in acquisition order.

    Parameters
    ----------
    bvecs: numpy.array of shape (N, 3)
    shell_idx: numpy.array of shape (N,)
        Shell index of each volume, -1 for b0s.
    bvals: list
        b-value of each shell, indexed by shell_idx.

    Returns
    -------
    data: dict
    """
    bvecs = np.asarray(bvecs, dtype=float)
    shell_idx = np.asarray(shell_idx)
    dw = np.flatnonzero(shell_idx != -1)
    if len(dw) == 0:
        raise ValueError("No diffusion-weighted volume to plot.")

    vol = dw
    vec = bvecs[dw] / np.linalg.norm(bvecs[dw], axis=1)[:, None]
    shell = shell_idx[dw]
    bv = np.array([bvals[s] for s in shell], dtype=float)
    shells = sorted(np.unique(shell), key=lambda s: bvals[s])
    bmax = max(bvals[s] for s in shells)
    radius = np.sqrt(bv / bmax)
    order = np.arange(1, len(dw) + 1)

    # Running gaps: once each volume is acquired, on its shell and pooled.
    run_shell = [compute_max_angular_gap(vec[:k + 1][shell[:k + 1] ==
                                                     shell[k]])
                 for k in range(len(dw))]
    run_all = [compute_max_angular_gap(vec[:k + 1]) for k in range(len(dw))]

    shell_info = []
    for rank, s in enumerate(shells):
        m = shell == s
        shell_info.append({
            'shell': int(s), 'b': float(bvals[s]), 'n': int(m.sum()),
            'radius': float(np.sqrt(bvals[s] / bmax)),
            'gap': compute_max_angular_gap(vec[m]),
            # Largest shell first gets circles; the others stand out more.
            'marker': _SHELL_MARKERS[(len(shells) - 1 - rank) %
                                     len(_SHELL_MARKERS)]})

    colors = _turbo_hex(order, 1, order.max())
    points = [{'x': float(p[0]), 'y': float(p[1]), 'z': float(p[2]),
               'r': float(r), 'order': int(o), 'vol': int(v), 'b': float(b),
               'shell': int(s), 'bvec': [round(float(c), 4) for c in p],
               'gapShell': float(gs), 'gapAll': float(ga), 'color': c}
              for p, r, o, v, b, s, gs, ga, c in
              zip(vec, radius, order, vol, bv, shell, run_shell, run_all,
                  colors)]
    nb_b0 = int(np.sum(shell_idx == -1))
    return {'points': points, 'shells': shell_info,
            'gapAll': compute_max_angular_gap(vec),
            'maxOrder': int(order.max()), 'nbB0': nb_b0,
            'colorbar': _turbo_hex(np.linspace(0, 1, 11), 0, 1)}


def _gap_lines(data):
    lines = ['b={:g} ({} dirs): {:.1f}°'.format(s['b'], s['n'], s['gap'])
             for s in data['shells']]
    if len(data['shells']) > 1:
        lines.append('All shells pooled ({} dirs): {:.1f}°'.format(
            len(data['points']), data['gapAll']))
    return lines


def plot_gradient_sampling_png(bvecs, shell_idx, bvals, filename,
                               views=(35, 215)):
    """
    Save a static figure of the gradient directions on concentric spheres,
    colored by order of acquisition (turbo), seen from two opposite sides.

    Parameters
    ----------
    bvecs: numpy.array of shape (N, 3)
    shell_idx: numpy.array of shape (N,)
        Shell index of each volume, -1 for b0s.
    bvals: list
        b-value of each shell, indexed by shell_idx.
    filename: str
        Output .png file.
    views: tuple of float
        Azimuths (degrees) of the views.
    """
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.cm import ScalarMappable
    from matplotlib.colors import Normalize
    from matplotlib.lines import Line2D

    data = _prepare_sampling_data(bvecs, shell_idx, bvals)
    pts = data['points']
    ink, muted, grid = '#1f1f1f', '#6b6b6b', '#cfcfcf'

    fig = plt.figure(figsize=(6.5 * len(views), 6.8))
    for i, azim in enumerate(views):
        ax = fig.add_subplot(1, len(views), i + 1, projection='3d',
                             computed_zorder=False)
        u, v = np.mgrid[0:2 * np.pi:25j, 0:np.pi:13j]
        for s in data['shells']:
            r = s['radius']
            ax.plot_wireframe(r * np.cos(u) * np.sin(v),
                              r * np.sin(u) * np.sin(v), r * np.cos(v),
                              color=grid, linewidth=0.3, alpha=0.7,
                              zorder=0)
        for s in data['shells']:
            sp = [p for p in pts if p['shell'] == s['shell']]
            xyz = np.array([[p['x'], p['y'], p['z']] for p in sp]) * \
                s['radius']
            inner = s['radius'] < 1
            ax.scatter(*xyz.T, c=[p['color'] for p in sp],
                       marker=_MPL_MARKERS[s['marker']],
                       s=110 if inner else 45,
                       edgecolors=ink if inner else 'white',
                       linewidths=1.1, depthshade=False, zorder=2)
        for p in pts:
            # Label just above the marker (along z), so that it stays
            # readable for directions seen face-on.
            ax.text(p['x'] * p['r'], p['y'] * p['r'],
                    p['z'] * p['r'] + (0.12 if p['r'] < 1 else 0.09),
                    str(p['order']), fontsize=7.5,
                    color=ink, ha='center', va='center', zorder=3,
                    fontweight='bold' if p['r'] < 1 else 'normal')
        ax.view_init(elev=20, azim=azim)
        ax.set_box_aspect((1, 1, 1))
        ax.set_xlim(-1, 1)
        ax.set_ylim(-1, 1)
        ax.set_zlim(-1, 1)
        ax.set_axis_off()
        ax.set_title('View from azimuth {}°'.format(azim), fontsize=10,
                     color=muted)
        if i == 0:
            handles = [Line2D([], [], linestyle='',
                              marker=_MPL_MARKERS[s['marker']],
                              markersize=9 if s['radius'] < 1 else 7,
                              markerfacecolor='#9aa0a6',
                              markeredgecolor=ink if s['radius'] < 1
                              else 'white')
                       for s in data['shells']]
            labels = ['b={:g} ({} dirs, gap {:.1f}°)'.format(
                s['b'], s['n'], s['gap']) for s in data['shells']]
            ax.legend(handles, labels, loc='lower left', fontsize=9,
                      frameon=False)

    sm = ScalarMappable(norm=Normalize(1, data['maxOrder']), cmap='turbo')
    cb = fig.colorbar(sm, ax=fig.axes, shrink=0.6, pad=0.02)
    cb.set_label('Order of acquisition (among DW volumes)', color=ink)
    fig.suptitle('Gradient directions colored by acquisition order '
                 '(sphere radius ∝ sqrt(b))\nLargest angular gap: ' +
                 '; '.join(_gap_lines(data)), fontsize=11, color=ink)
    fig.savefig(filename, dpi=200, bbox_inches='tight')
    plt.close(fig)


def save_gradient_sampling_html(bvecs, shell_idx, bvals, filename,
                                title='Gradient sampling'):
    """
    Save an interactive, self-contained HTML figure of the gradient
    directions on concentric spheres, colored by order of acquisition
    (turbo). Drag to rotate, hover a direction for its details (volume,
    b-value, b-vector, largest gap once acquired), toggle the line joining
    the directions in acquisition order.

    Parameters
    ----------
    bvecs: numpy.array of shape (N, 3)
    shell_idx: numpy.array of shape (N,)
        Shell index of each volume, -1 for b0s.
    bvals: list
        b-value of each shell, indexed by shell_idx.
    filename: str
        Output .html file.
    title: str
        Title of the page.
    """
    data = _prepare_sampling_data(bvecs, shell_idx, bvals)
    data['title'] = title
    page = _HTML_TEMPLATE.replace('__TITLE__', _escape(title)) \
        .replace('__DATA__', json.dumps(data).replace('</', '<\\/'))
    with open(filename, 'w', encoding='utf-8') as f:
        f.write(page)


def _escape(text):
    return (text.replace('&', '&amp;').replace('<', '&lt;')
            .replace('>', '&gt;'))


_HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>__TITLE__</title>
<style>
  :root { --ink: #1f1f1f; --muted: #6b6b6b; --line: #d4d4d4; }
  body { margin: 0; font: 14px/1.4 system-ui, -apple-system, "Segoe UI",
         Roboto, sans-serif; color: var(--ink); background: #fff; }
  header { padding: 14px 18px 0; }
  h1 { font-size: 18px; font-weight: 600; margin: 0 0 2px; }
  .sub { color: var(--muted); font-size: 13px; }
  main { display: flex; flex-wrap: wrap; gap: 12px; padding: 8px 18px 18px; }
  #wrap { position: relative; flex: 1 1 520px; min-width: 320px;
          height: min(78vh, 760px); }
  canvas { width: 100%; height: 100%; display: block; cursor: grab;
           touch-action: none; }
  canvas:active { cursor: grabbing; }
  aside { flex: 0 0 250px; display: flex; flex-direction: column;
          gap: 14px; }
  .box { border: 1px solid var(--line); border-radius: 8px;
         padding: 10px 12px; }
  .box h2 { font-size: 13px; font-weight: 600; margin: 0 0 6px; }
  .row { display: flex; align-items: center; gap: 8px; margin: 4px 0; }
  .row svg { flex: 0 0 auto; }
  .muted { color: var(--muted); font-size: 12px; }
  .cbar { height: 12px; border-radius: 3px; margin: 4px 0 2px; }
  .cbar-ticks { display: flex; justify-content: space-between;
                font-size: 12px; color: var(--muted); }
  .seg { display: inline-flex; border: 1px solid var(--line);
         border-radius: 6px; overflow: hidden; }
  .seg button { border: 0; background: #fff; padding: 5px 12px;
                font: inherit; cursor: pointer; color: var(--ink); }
  .seg button + button { border-left: 1px solid var(--line); }
  .seg button[aria-pressed="true"] { background: #eef3fb;
                                     font-weight: 600; }
  .plain { border: 1px solid var(--line); border-radius: 6px;
           background: #fff; padding: 5px 12px; font: inherit;
           cursor: pointer; }
  #tip { position: absolute; pointer-events: none; display: none;
         background: #fff; border: 1px solid var(--line);
         border-radius: 6px; padding: 7px 9px; font-size: 12px;
         box-shadow: 0 2px 8px rgba(0,0,0,.12); white-space: nowrap; }
  table { border-collapse: collapse; font-size: 13px; }
  td { padding: 1px 0; } td.num { text-align: right; padding-left: 10px;
  font-variant-numeric: tabular-nums; }
</style>
</head>
<body>
<header>
  <h1>Gradient directions colored by acquisition order</h1>
  <div class="sub" id="sub"></div>
</header>
<main>
  <div id="wrap"><canvas id="cv"></canvas><div id="tip"></div></div>
  <aside>
    <div class="box">
      <h2>Acquisition path</h2>
      <div class="seg" role="group" aria-label="Acquisition path">
        <button id="pathOn" aria-pressed="true">Path: on</button>
        <button id="pathOff" aria-pressed="false">Path: off</button>
      </div>
    </div>
    <div class="box">
      <h2>Shells</h2>
      <div id="legend"></div>
    </div>
    <div class="box">
      <h2>Largest angular gap <span class="muted">(lower is better)</span>
      </h2>
      <table id="gaps"></table>
    </div>
    <div class="box">
      <h2>Order of acquisition</h2>
      <div class="cbar" id="cbar"></div>
      <div class="cbar-ticks"><span>1 (first)</span>
        <span id="cmax"></span></div>
    </div>
    <div><button class="plain" id="reset">Reset view</button></div>
    <div class="muted">Drag to rotate, hover a direction for details.
      Sphere radius &prop; sqrt(b). Order counts diffusion-weighted volumes
      only.</div>
  </aside>
</main>
<script>
const D = __DATA__;
const $ = id => document.getElementById(id);
const cv = $('cv'), ctx = cv.getContext('2d');
const wrap = $('wrap'), tip = $('tip');
const INK = '#1f1f1f', MUTED = '#6b6b6b';
let yaw = 0.6, pitch = 0.35, showPath = true, hover = null, proj = [];
const shellOf = {};
D.shells.forEach(s => shellOf[s.shell] = s);
const f1 = v => v.toFixed(1);

$('sub').textContent =
  D.shells.map(s => `b=${s.b} (${s.n} dirs)`).join(', ') +
  (D.nbB0 ? `, plus ${D.nbB0} b0` : '');
$('cmax').textContent = D.maxOrder + ' (last)';
$('cbar').style.background =
  'linear-gradient(to right,' + D.colorbar.join(',') + ')';

function markerSVG(kind) {
  const f = '#9aa0a6', st = `fill="${f}" stroke="${INK}" stroke-width="1"`;
  const shapes = {
    circle: `<circle cx="8" cy="8" r="5" fill="${f}"/>`,
    diamond: `<path d="M8 1.5 L14.5 8 L8 14.5 L1.5 8Z" ${st}/>`,
    square: `<rect x="2.5" y="2.5" width="11" height="11" ${st}/>`,
    triangle: `<path d="M8 1.5 L14.5 13.5 L1.5 13.5Z" ${st}/>`};
  return `<svg width="16" height="16" aria-hidden="true">` +
    `${shapes[kind]}</svg>`;
}
$('legend').innerHTML = D.shells.map(s =>
  `<div class="row">${markerSVG(s.marker)}` +
  `<span>b=${s.b}: ${s.n} dirs</span></div>`).join('');
const gapRow = (name, g) =>
  `<tr><td>${name}</td><td class="num">${f1(g)}°</td></tr>`;
$('gaps').innerHTML =
  D.shells.map(s => gapRow(`b=${s.b}`, s.gap)).join('') +
  (D.shells.length > 1 ? gapRow('All shells pooled', D.gapAll) : '');

function setPath(on) {
  showPath = on;
  $('pathOn').setAttribute('aria-pressed', on);
  $('pathOff').setAttribute('aria-pressed', !on);
  draw();
}
$('pathOn').onclick = () => setPath(true);
$('pathOff').onclick = () => setPath(false);
$('reset').onclick = () => { yaw = 0.6; pitch = 0.35; draw(); };

// Rotation: yaw about z (up), then pitch about screen x. Returns
// [screen right, screen up, depth toward viewer].
function rot(x, y, z) {
  const cy = Math.cos(yaw), sy = Math.sin(yaw);
  const x1 = cy * x - sy * y, y1 = sy * x + cy * y;
  const cp = Math.cos(pitch), sp = Math.sin(pitch);
  return [x1, cp * z - sp * y1, sp * z + cp * y1];
}
let W, H, S, CX, CY;
function resize() {
  const r = wrap.getBoundingClientRect();
  const dpr = window.devicePixelRatio || 1;
  cv.width = r.width * dpr;
  cv.height = r.height * dpr;
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  W = r.width; H = r.height;
  S = Math.min(W, H) * 0.40; CX = W / 2; CY = H / 2;
  draw();
}
function toScreen(v) { return [CX + v[0] * S, CY - v[1] * S, v[2]]; }
function line(a, b) {
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]);
  ctx.stroke();
}
const sph = (R, th, ph) => [R * Math.sin(th) * Math.cos(ph),
                            R * Math.sin(th) * Math.sin(ph),
                            R * Math.cos(th)];

function drawSpheres() {
  for (const s of D.shells) {
    const R = s.radius, lines = [], N = 64;
    for (let k = 0; k < 12; k++) {             // meridians
      const l = [];
      for (let t = 0; t <= N; t++) {
        l.push(sph(R, t * 2 * Math.PI / N, k * Math.PI / 12));
      }
      lines.push(l);
    }
    for (let k = 1; k < 6; k++) {              // parallels
      const l = [];
      for (let t = 0; t <= N; t++) {
        l.push(sph(R, k * Math.PI / 6, t * 2 * Math.PI / N));
      }
      lines.push(l);
    }
    ctx.lineWidth = 0.7;
    for (const l of lines) {
      for (let i = 0; i < l.length - 1; i++) {
        const a = toScreen(rot(...l[i])), b = toScreen(rot(...l[i + 1]));
        ctx.strokeStyle = (a[2] + b[2]) > 0 ? 'rgba(120,120,120,.30)'
                                            : 'rgba(120,120,120,.10)';
        line(a, b);
      }
    }
    ctx.strokeStyle = 'rgba(120,120,120,.45)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.arc(CX, CY, R * S, 0, 2 * Math.PI);
    ctx.stroke();
  }
}
function poly(pts) {
  ctx.moveTo(...pts[0]);
  pts.slice(1).forEach(p => ctx.lineTo(...p));
  ctx.closePath();
}
function drawMarker(kind, x, y, k, fill, back) {
  ctx.globalAlpha = back ? 0.45 : 1;
  ctx.fillStyle = fill;
  ctx.beginPath();
  if (kind === 'circle') ctx.arc(x, y, k, 0, 2 * Math.PI);
  else if (kind === 'diamond') {
    const d = k * 1.3;
    poly([[x, y - d], [x + d, y], [x, y + d], [x - d, y]]);
  } else if (kind === 'square') ctx.rect(x - k, y - k, 2 * k, 2 * k);
  else {
    poly([[x, y - k * 1.3], [x + k * 1.2, y + k * 0.9],
          [x - k * 1.2, y + k * 0.9]]);
  }
  ctx.fill();
  ctx.lineWidth = kind === 'circle' ? 1.5 : 1.2;
  ctx.strokeStyle = kind === 'circle' ? '#fff' : INK;
  ctx.stroke();
  ctx.globalAlpha = 1;
}
function draw() {
  if (!W) return;
  ctx.clearRect(0, 0, W, H);
  drawSpheres();
  proj = D.points.map(p => {
    const v = toScreen(rot(p.x * p.r, p.y * p.r, p.z * p.r));
    return {p, sx: v[0], sy: v[1], z: v[2]};
  });
  if (showPath) {
    ctx.lineWidth = 2.5;
    ctx.lineCap = 'round';
    for (let i = 0; i < proj.length - 1; i++) {
      const a = proj[i], b = proj[i + 1];
      ctx.globalAlpha = (a.z + b.z) > 0 ? 0.9 : 0.45;
      ctx.strokeStyle = a.p.color;
      line([a.sx, a.sy], [b.sx, b.sy]);
    }
    ctx.globalAlpha = 1;
  }
  const sorted = [...proj].sort((a, b) => a.z - b.z);
  ctx.textAlign = 'center';
  for (const q of sorted) {
    const sh = shellOf[q.p.shell], inner = sh.radius < 1;
    const size = (inner ? 7 : 5.5) * (q === hover ? 1.4 : 1);
    drawMarker(sh.marker, q.sx, q.sy, size, q.p.color, q.z < 0);
    ctx.fillStyle = q.z < 0 ? MUTED : INK;
    ctx.font = (inner ? '600 ' : '') + '11px system-ui, sans-serif';
    ctx.fillText(q.p.order, q.sx, q.sy - size - 5);
  }
}

function hideTip() {
  tip.style.display = 'none';
  if (hover) { hover = null; draw(); }
}
let drag = null;
cv.addEventListener('pointerdown', e => {
  drag = [e.clientX, e.clientY];
  cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointerup', () => { drag = null; });
cv.addEventListener('pointermove', e => {
  const r = cv.getBoundingClientRect();
  const mx = e.clientX - r.left, my = e.clientY - r.top;
  if (drag) {
    yaw -= (e.clientX - drag[0]) * 0.01;
    pitch += (e.clientY - drag[1]) * 0.01;
    pitch = Math.max(-1.5, Math.min(1.5, pitch));
    drag = [e.clientX, e.clientY];
    hover = null;
    tip.style.display = 'none';
    draw();
    return;
  }
  let best = null, bd = 12 * 12;
  for (const q of proj) {
    const d = (q.sx - mx) ** 2 + (q.sy - my) ** 2;
    if (d < bd || (best && d === bd && q.z > best.z)) { bd = d; best = q; }
  }
  if (!best) { hideTip(); return; }
  if (best !== hover) { hover = best; draw(); }
  const p = best.p;
  tip.innerHTML =
    `<b>Order ${p.order}</b> (volume ${p.vol})<br>b=${p.b}<br>` +
    `bvec = (${p.bvec.map(v => v.toFixed(3)).join(', ')})<br>` +
    `Largest gap once acquired:<br>${f1(p.gapShell)}° on this shell` +
    (D.shells.length > 1 ? `, ${f1(p.gapAll)}° pooled` : '');
  tip.style.display = 'block';
  tip.style.left = Math.min(mx + 14, W - tip.offsetWidth - 4) + 'px';
  tip.style.top = (my + 14) + 'px';
});
cv.addEventListener('pointerleave', hideTip);
window.addEventListener('resize', resize);
resize();
</script>
</body>
</html>
"""
