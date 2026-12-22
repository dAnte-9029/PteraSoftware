"""Optional finite rotational stiffness at welded frame intersections."""

import numpy as np
from scipy import sparse as sp


def compliance(frame, d, blocks, rods, joints, stiffness, axes):
    """Schur complement of massless relative rod rotations at a shared translation.
    Each crossing has one continuous secondary rod rotation, shared across both spans.
    Global rotations refer to the first (lowest numbered) rod at each junction.
    """
    index = {}
    stiffness = np.broadcast_to(stiffness, (len(joints),))
    if np.any(stiffness <= 0):
        raise ValueError("positive joint stiffness required")
    for j, node in enumerate(joints):
        main, other = [r for r, segments in enumerate(rods) if node in segments]
        for a, axis in enumerate(axes):
            index[other, 3 * node + axis] = len(axes) * j + a
    rows = []
    cols = []
    vals = []
    groups = np.repeat(np.arange(len(rods)), list(map(len, rods)))
    for r, ids, k in zip(groups, d, blocks):
        for i, node in enumerate(ids):
            if (r, node) in index:
                rows.extend(ids)
                cols.extend([index[r, node]] * len(ids))
                vals.extend(k[:, i])
    U = sp.coo_matrix((vals, (rows, cols)), shape=(frame.shape[0], len(index))).tocsr()
    # Joints may share an element, so retain off-diagonal relative couplings.
    W = np.diag(np.repeat(stiffness.astype(float), len(axes)))
    for r, ids, k in zip(groups, d, blocks):
        local = [i for i, n in enumerate(ids) if (r, n) in index]
        if local:
            jj = [index[r, ids[i]] for i in local]
            W[np.ix_(jj, jj)] += k[np.ix_(local, local)]
    Z = U @ sp.csr_matrix(np.linalg.inv(W)) @ U.T
    return frame - (Z + Z.T) * 0.5
