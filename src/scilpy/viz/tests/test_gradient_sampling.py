# -*- coding: utf-8 -*-
import json
import os
import tempfile

import numpy as np

from scilpy.gradients.gen_gradient_sampling import generate_gradient_sampling
from scilpy.gradients.optimize_gradient_sampling import (
    add_b0s_to_bvecs, order_incremental)
from scilpy.viz.gradient_sampling import (
    _prepare_sampling_data, plot_gradient_sampling_png,
    save_gradient_sampling_html)


def _scheme():
    np.random.seed(0)
    bvecs, idx = generate_gradient_sampling([4, 8], 0)
    bvecs, idx = order_incremental(bvecs, idx)
    bvecs, idx, _ = add_b0s_to_bvecs(bvecs, idx, start_b0=True, b0_every=6)
    return bvecs, idx, [600.0, 1200.0, 0.0]


def test_prepare_sampling_data():
    bvecs, idx, bvals = _scheme()
    data = _prepare_sampling_data(bvecs, idx, bvals)
    assert len(data['points']) == 12
    assert data['nbB0'] == len(idx) - 12
    assert [p['order'] for p in data['points']] == list(range(1, 13))
    # Volumes skip the b0s.
    assert all(idx[p['vol']] != -1 for p in data['points'])
    # Inner shell has radius sqrt(600 / 1200), outer 1.
    radii = sorted(s['radius'] for s in data['shells'])
    assert np.allclose(radii, [np.sqrt(0.5), 1])
    # Running gaps decrease and end at the final gaps.
    gaps = [p['gapAll'] for p in data['points']]
    assert np.all(np.diff(gaps) <= 1e-9)
    assert np.isclose(gaps[-1], data['gapAll'])


def test_save_figures():
    bvecs, idx, bvals = _scheme()
    with tempfile.TemporaryDirectory() as d:
        png = os.path.join(d, 'f.png')
        html = os.path.join(d, 'f.html')
        plot_gradient_sampling_png(bvecs, idx, bvals, png)
        save_gradient_sampling_html(bvecs, idx, bvals, html, title='a<b')
        with open(png, 'rb') as f:
            assert f.read(8) == b'\x89PNG\r\n\x1a\n'
        with open(html, encoding='utf-8') as f:
            page = f.read()
    assert '<title>a&lt;b</title>' in page
    # Data embedded as valid JSON, no external resource loaded.
    raw = page.split('const D = ', 1)[1].split(';\n', 1)[0]
    assert len(json.loads(raw)['points']) == 12
    assert 'src="http' not in page and "href=\"http" not in page
