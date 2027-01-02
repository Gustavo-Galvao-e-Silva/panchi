class DependentVectorsError(ValueError):
    """
    Raised by Gram-Schmidt when a vector reduces to squared length 0.

    Gram-Schmidt removes each vector's projections onto the previously
    produced orthogonal directions. If the remainder has squared length 0
    (v · v = 0), it cannot be normalized. For real vectors this means the
    vector is in the span of the earlier ones. This subclass of ValueError
    lets callers keep catching ValueError, while eigen_qr catches this class
    to tell dependent input apart from other errors.
    """
