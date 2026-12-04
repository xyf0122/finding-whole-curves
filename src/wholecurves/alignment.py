"""Small helpers on design alignments shared by the learned layer."""
import numpy as np
LAMBDA_FIELDS = ('white_S0', 'white_lambda_long', 'white_lambda_finite', 'brownian_lambda', 'ou_white_envelope', 'ou_brownian_envelope', 'ou_rw_kappa_bound', 'planning_lambda')

def planning_lambdas(delta, length, h, noise, half_window=None):
    """Known-noise, small-deflection, dense-grid planning values, not certificates."""
    result = dict.fromkeys(LAMBDA_FIELDS)
    if noise is None:
        return result
    if length < 0 or h <= 0 or (half_window is not None and half_window < length / 2):
        raise ValueError('invalid planning geometry')
    u = 0.0 if half_window is None else length / half_window
    ca = 1 - 10 * u / 9 + 5 * u * u / 12 - 5 * u ** 3 / 96

    def white(s0):
        long = delta ** 2 * length ** 3 / (320 * s0)
        return (long, long * ca)

    def brownian(kappa):
        return delta ** 2 * length * (1 - 3 * u / 8) / (24 * kappa)
    kind = noise['kind']
    if kind == 'white':
        s0 = h * noise['sigma'] ** 2
        long, finite = white(s0)
        result.update(white_S0=s0, white_lambda_long=long, white_lambda_finite=finite if half_window is not None else None, planning_lambda=finite)
    elif kind == 'brownian':
        value = brownian(noise['kappa'])
        result.update(brownian_lambda=value, planning_lambda=value)
    elif kind in {'ou', 'ou_white'}:
        sc, ell, sw = (noise['sigma_c'], noise['ell'], noise.get('sigma_w', 0.0))
        s0 = h * (sw ** 2 + sc ** 2 / np.tanh(h / (2 * ell)))
        _, white_bound = white(s0)
        kappa_bound = sc ** 2 / ell + 2 * sw ** 2 / h
        brown_bound = brownian(kappa_bound)
        result.update(white_S0=s0, ou_white_envelope=white_bound, ou_brownian_envelope=brown_bound, ou_rw_kappa_bound=kappa_bound, planning_lambda=max(white_bound, brown_bound))
    else:
        raise ValueError(kind)
    return result
