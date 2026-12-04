"""Dihedral symmetry transforms, applied identically to states and policy labels."""

import numpy as np


def augment(x, mask, policy, z, size, rng):
    transform = rng.randrange(8)

    def apply(a):
        a = np.rot90(a, transform % 4, axes=(-2, -1))
        if transform >= 4:
            a = np.flip(a, axis=-1)
        return a.copy()

    return (
        apply(x.reshape(2, size, size)).reshape(-1),
        apply(mask.reshape(size, size)).reshape(-1),
        apply(policy.reshape(size, size)).reshape(-1),
        z,
    )
