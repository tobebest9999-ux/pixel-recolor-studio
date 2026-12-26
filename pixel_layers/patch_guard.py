import numpy as np


def guard(patch: np.ndarray, support: np.ndarray, x: int, y: int) -> np.ndarray:
    """Limit same-color fill to nearby small islands or the AI edit and its rim."""
    p = np.asarray(patch, dtype=bool)
    s = np.asarray(support, dtype=bool)
    if p.ndim != 2 or p.shape != s.shape:
        raise ValueError("patch and support must be 2D arrays of the same shape")
    h, w = p.shape
    out = np.zeros((h, w), dtype=bool)
    if not (0 <= y < h and 0 <= x < w) or not p[y, x]:
        return out
    allowed = s.copy()
    allowed[1:, :] |= s[:-1, :]
    allowed[:-1, :] |= s[1:, :]
    allowed[:, 1:] |= s[:, :-1]
    allowed[:, :-1] |= s[:, 1:]
    allowed[y, x] = True
    yy, xx = np.nonzero(p)
    if yy.size <= 16 and np.max(np.abs(yy - y)) <= 3 and np.max(np.abs(xx - x)) <= 3:
        allowed |= p
    domain = p & allowed
    out[y, x] = True
    while True:
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]
        nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]
        nxt[:, :-1] |= out[:, 1:]
        nxt &= domain
        if np.array_equal(nxt, out):
            return out
        out = nxt
