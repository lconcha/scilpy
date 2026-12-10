# -*- coding: utf-8 -*-

import numpy as np
from scipy.spatial import ConvexHull, QhullError


def random_uniform_on_sphere(nb_vectors):
    """
    Creates a set of K pseudo-random unit vectors, following a uniform
    distribution on the sphere. Reference: Emmanuel Caruyer's code
    (https://github.com/ecaruyer).

    This is not intended to create a perfect result. It's usually the
    initialization step of a repulsion strategy.

    Parameters
    ----------
    nb_vectors: int
        Number of vectors

    Returns
    -------
    bvecs: nd.array of shape (nb_vectors, 3)
        Pseudo-random unit vectors
    """
    # Note. Caruyer's docstring says it's a uniform on the half-sphere, but
    # plotted a few results: it is one the whole sphere.
    phi = 2 * np.pi * np.random.rand(nb_vectors)

    r = 2 * np.sqrt(np.random.rand(nb_vectors))
    theta = 2 * np.arcsin(r / 2)

    # See here:
    # https://www.bogotobogo.com/Algorithms/uniform_distribution_sphere.php
    # They seem to be using something like this instead:
    # theta = np.arccos(2 * np.random.rand(nb_vectors) - 1.0)

    bvecs = np.zeros((nb_vectors, 3))
    bvecs[:, 0] = np.sin(theta) * np.cos(phi)
    bvecs[:, 1] = np.sin(theta) * np.sin(phi)
    bvecs[:, 2] = np.cos(theta)

    return bvecs


def compute_max_angular_gap(bvecs):
    """
    Largest angular gap left by a set of gradient directions (also known as
    the covering radius): the angle, in degrees, from the point of the sphere
    that is farthest from any direction to its nearest direction. Lower is
    better. Directions are antipodally symmetric (g and -g are equivalent).

    Computed exactly: the convex hull of the directions and their antipodes
    triangulates the sphere; each facet defines an empty spherical cap,
    centered on the facet's outward normal, and the largest of these caps
    gives the gap.

    Parameters
    ----------
    bvecs: numpy.array of shape (N, 3)
        Gradient directions (non-zero; they are normalized here).

    Returns
    -------
    gap: float
        The largest angular gap in degrees, between 0 and 90.
    """
    bvecs = np.asarray(bvecs, dtype=float).reshape(-1, 3)
    norms = np.linalg.norm(bvecs, axis=1)
    bvecs = bvecs[norms > 0] / norms[norms > 0, None]
    if len(bvecs) == 0:
        raise ValueError("No non-zero direction given.")

    points = np.vstack([bvecs, -bvecs])
    try:
        hull = ConvexHull(points)
    except QhullError:
        # All directions lie in a single plane (e.g. 1 or 2 directions): the
        # normal of that plane is 90 degrees away from all of them.
        return 90.0

    normals = hull.equations[:, :3]
    # All 3 vertices of a facet are equidistant from its normal.
    cos_angles = np.einsum('ij,ij->i', normals, points[hull.simplices[:, 0]])
    return float(np.degrees(np.arccos(np.clip(cos_angles.min(), -1, 1))))


def get_new_gtab_order(ref_gradient_table, dwi, bvals, bvecs):
    """
    Find the sorting order that could be applied to the bval and bvec files to
    obtain the same order as in the reference gradient table.

    This is mostly useful to reorder bval and bvec files in the order they were
    acquired by the Philips scanner (before version 5.6).

    Parameters
    ----------
    ref_gradient_table: nd.array
        Gradient table, of shape (N, 4). It will use as reference for the
        ordering of b-vectors.
        Ex: Could be the result of scil_gradients_generate_sampling.py
    dwi: nibabel image
        dwi of shape (x, y, z, N). Only used to confirm the dwi's shape.
    bvals : array, (N,)
        bvals that need to be reordered.
    bvecs : array, (N, 3)
        bvecs that need to be reordered.

    Returns
    -------
    new_index: nd.array
        New index to reorder bvals/bvec
    """
    if not (len(bvecs) == dwi.shape[3] == len(bvals) ==
            len(ref_gradient_table)):
        raise ValueError('bvec/bval/dwi and reference table do not contain '
                         'the same number of gradients.')

    ref_bval = np.unique(ref_gradient_table[:, 3])
    ref_dwi_shells = ref_bval[ref_bval > 1]
    ref_b0s = ref_bval[ref_bval < 1]

    dwi_shells = np.unique(bvals[bvals > 1])
    b0s = np.unique(bvals[bvals < 1])

    if len(ref_dwi_shells) != len(dwi_shells) or \
       len(ref_b0s) != len(b0s):
        raise ValueError('bvec/bval/dwi and reference table do not contain '
                         'the same shells.')

    new_index = np.zeros(bvals.shape)

    for nbval in ref_bval:
        curr_bval = np.where(bvals == nbval)[0]
        curr_bval_table = np.where(ref_gradient_table[:, 3] == nbval)[0]

        if len(curr_bval) != len(curr_bval_table):
            raise ValueError('bval/bvec and orginal table do not contain '
                             'the same number of gradients for shell {}.'
                             .format(curr_bval))

        new_index[curr_bval_table] = curr_bval

    return new_index.astype(int)
