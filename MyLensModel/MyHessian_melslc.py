import numpy as np
import numba
import cmath

from .utils import sign


@numba.njit(cache=True)
def hessian_in_es_single(x, y, a, q, psi, sig_0):
    b = a * q
    e = (a - b) / (a + b)
    e2ipsi = cmath.exp(2j * psi)
    dIin_dx = (1 - e * e2ipsi) * sig_0
    fxx, fyx = dIin_dx.real, dIin_dx.imag
    dIin_dy = 1j * (sig_0 + e * sig_0 * e2ipsi)
    fxy, fyy = dIin_dy.real, dIin_dy.imag
    return fxx, fxy, fyx, fyy


@numba.njit(cache=True)
def hessian_ext_es_single(x, y, a, q, psi, sig_0):
    #####################################
    ## special case when q=1, avoid ZeroDivisionError
    if q == 1:
        fxx = sig_0 * a**2 * (y**2 - x**2) / (x**2 + y**2) ** 2
        fxy = sig_0 * a**2 * (-2 * x * y) / (x**2 + y**2) ** 2
        fyx = fxy
        fyy = sig_0 * a**2 * (x**2 - y**2) / (x**2 + y**2) ** 2
        return fxx, fxy, fyx, fyy
    #####################################
    z = complex(x, y)
    zb = z.conjugate()
    b = a * q
    f2 = a**2 - b**2
    e2ipsi = cmath.exp(2j * psi)
    eipsi = cmath.exp(1j * psi)
    dIout_dzb = (
        2
        * a
        * b
        / f2
        * sig_0
        * (
            e2ipsi
            - (zb * e2ipsi * eipsi)
            / (sign(zb * eipsi) * cmath.sqrt(zb**2 * e2ipsi - complex(f2, -0.0)))
        )
    )
    fxx, fyx = dIout_dzb.real, dIout_dzb.imag
    dIout_dy = -1j * dIout_dzb
    fxy, fyy = dIout_dy.real, dIout_dy.imag
    return fxx, fxy, fyx, fyy


@numba.njit(cache=True)
def hessian_es_single_0d(x, y, a, q, psi, sigma_0, center_x, center_y):
    b = a * q

    x_ = x - center_x
    y_ = y - center_y
    x_rot = x_ * np.cos(psi) + y_ * np.sin(psi)
    y_rot = -x_ * np.sin(psi) + y_ * np.cos(psi)

    if (x_rot**2 / a**2) + (y_rot**2 / b**2) <= 1:
        fxx, fxy, fyx, fyy = hessian_in_es_single(x_, y_, a, q, psi, sigma_0)
    else:
        fxx, fxy, fyx, fyy = hessian_ext_es_single(x_, y_, a, q, psi, sigma_0)
    return fxx, fxy, fyx, fyy


@numba.njit(cache=True)
def hessian_es_single_1d(X, Y, a, q, psi, sigma_0, center_x, center_y):
    b = a * q

    x_ = X - center_x
    y_ = Y - center_y
    x_rot = x_ * np.cos(psi) + y_ * np.sin(psi)
    y_rot = -x_ * np.sin(psi) + y_ * np.cos(psi)

    fxx = np.zeros_like(X)
    fxy = np.zeros_like(X)
    fyx = np.zeros_like(X)
    fyy = np.zeros_like(X)

    for i in range(len(X)):
        if (x_rot[i] ** 2 / a**2) + (y_rot[i] ** 2 / b**2) <= 1:
            _fxx, _fxy, _fyx, _fyy = hessian_in_es_single(
                x_[i], y_[i], a, q, psi, sigma_0
            )
        else:
            _fxx, _fxy, _fyx, _fyy = hessian_ext_es_single(
                x_[i], y_[i], a, q, psi, sigma_0
            )
        fxx[i] = _fxx
        fxy[i] = _fxy
        fyx[i] = _fyx
        fyy[i] = _fyy

    return fxx, fxy, fyx, fyy


@numba.njit(cache=True)
def hessian_es_single(X, Y, a, q, psi, sigma_0, center_x, center_y):
    b = a * q

    x_ = X - center_x
    y_ = Y - center_y
    x_rot = x_ * np.cos(psi) + y_ * np.sin(psi)
    y_rot = -x_ * np.sin(psi) + y_ * np.cos(psi)

    fxx = np.zeros_like(X)
    fxy = np.zeros_like(X)
    fyx = np.zeros_like(X)
    fyy = np.zeros_like(X)

    m, n = X.shape

    for i in range(m):
        for j in range(n):
            if (x_rot[i, j] ** 2 / a**2) + (y_rot[i, j] ** 2 / b**2) <= 1:
                _fxx, _fxy, _fyx, _fyy = hessian_in_es_single(
                    x_[i, j], y_[i, j], a, q, psi, sigma_0
                )
            else:
                _fxx, _fxy, _fyx, _fyy = hessian_ext_es_single(
                    x_[i, j], y_[i, j], a, q, psi, sigma_0
                )
            fxx[i, j] = _fxx
            fxy[i, j] = _fxy
            fyx[i, j] = _fyx
            fyy[i, j] = _fyy

    return fxx, fxy, fyx, fyy
