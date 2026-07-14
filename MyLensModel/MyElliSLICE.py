import numpy as np
import numba
import cmath

from skimage.measure import find_contours

from .utils import ellipse, sign
from .MyHessian_melslc import (
    hessian_es_single_0d,
    hessian_es_single_1d,
    hessian_es_single,
)

from lenstronomy.LensModel.lens_model import LensModel


######
## alpha_shear and hessian_shear
@numba.njit(cache=True)
def alpha_shear(x, y, gamma1, gamma2, ra_0=0, dec_0=0):
    """

    :param x: x-coordinate (angle)
    :param y: y0-coordinate (angle)
    :param gamma1: shear component
    :param gamma2: shear component
    :param ra_0: x/ra position where shear deflection is 0
    :param dec_0: y/dec position where shear deflection is 0
    :return: deflection angles
    """
    x_ = x - ra_0
    y_ = y - dec_0
    f_x = gamma1 * x_ + gamma2 * y_
    f_y = +gamma2 * x_ - gamma1 * y_
    return f_x, f_y


@numba.njit(cache=True)
def hessian_shear(x, y, gamma1, gamma2, ra_0=0, dec_0=0):
    """

    :param x: x-coordinate (angle)
    :param y: y0-coordinate (angle)
    :param gamma1: shear component
    :param gamma2: shear component
    :param ra_0: x/ra position where shear deflection is 0
    :param dec_0: y/dec position where shear deflection is 0
    :return: f_xx, f_xy, f_yx, f_yy
    """
    f_xx = gamma1
    f_yy = -gamma1
    f_xy = gamma2
    return f_xx, f_xy, f_xy, f_yy


######


@numba.njit(cache=True)
def alpha_in_es_single(x, y, a, q, psi, sig_0):
    """Deflection angle for (x,y) inside the elliptical slice.

    :param kwargs_slice: dict, dictionary with the slice definition
        (a,b,psi,sigma_0)
    """
    z = complex(x, y)
    zb = z.conjugate()
    b = a * q
    e = (a - b) / (a + b)
    e2ipsi = cmath.exp(2j * psi)
    I_in = (z - e * zb * e2ipsi) * sig_0
    return I_in.real, I_in.imag


@numba.njit(cache=True)
def alpha_ext_es_single(x, y, a, q, psi, sig_0):
    """Deflection angle for (x,y) outside the elliptical slice.

    :param kwargs_slice: dict, dictionary with the slice definition
        (a,b,psi,sigma_0)
    """
    z = complex(x, y)
    zb = z.conjugate()
    b = a * q
    f2 = a**2 - b**2

    #####################################
    ## special case when q=1, avoid ZeroDivisionError
    if q == 1:
        return sig_0 * a**2 * x / (x**2 + y**2), sig_0 * a**2 * y / (x**2 + y**2)
    #####################################

    e2ipsi = cmath.exp(2j * psi)
    eipsi = cmath.exp(1j * psi)

    I_out = (
        2
        * a
        * b
        / f2
        * (
            zb * e2ipsi
            - eipsi * sign(zb * eipsi) * cmath.sqrt(zb**2 * e2ipsi - complex(f2, -0.0))
        )
        * sig_0
    )
    I_out_real = I_out.real
    I_out_imag = I_out.imag

    # buf = zb ** 2 * e2ipsi - f2  ##problem with 0. and -0. giving different answers
    # if buf.real == 0:
    #     buf = complex(0, buf.imag)
    # if buf.imag == 0:
    #     buf = complex(buf.real, 0)

    return I_out_real, I_out_imag


@numba.njit(cache=True)
def alpha_es_single_0d(x, y, a, q, psi, sigma_0, center_x, center_y):
    """Lensing deflection angle.

    :param a: float, semi-major axis, must be positive
    :param b: float, semi-minor axis, must be positive
    :param psi: float, orientation in radian
    :param sigma_0: float, surface mass density, must be positive
    :param center_x: float, center on the x axis
    :param center_y: float, center on the y axis
    """

    b = a * q

    x_ = x - center_x
    y_ = y - center_y
    x_rot = x_ * np.cos(psi) + y_ * np.sin(psi)
    y_rot = -x_ * np.sin(psi) + y_ * np.cos(psi)

    if (x_rot**2 / a**2) + (y_rot**2 / b**2) <= 1:
        _ax, _ay = alpha_in_es_single(x_, y_, a, q, psi, sigma_0)
    else:
        _ax, _ay = alpha_ext_es_single(x_, y_, a, q, psi, sigma_0)

    return _ax, _ay


@numba.njit(cache=True)
def alpha_es_single_1d(X, Y, a, q, psi, sigma_0, center_x, center_y):
    """Lensing deflection angle.

    :param a: float, semi-major axis, must be positive
    :param b: float, semi-minor axis, must be positive
    :param psi: float, orientation in radian
    :param sigma_0: float, surface mass density, must be positive
    :param center_x: float, center on the x axis
    :param center_y: float, center on the y axis
    """

    # NOTE: X,Y are specified as 1D np.ndarray

    b = a * q

    x_ = X - center_x
    y_ = Y - center_y
    x_rot = x_ * np.cos(psi) + y_ * np.sin(psi)
    y_rot = -x_ * np.sin(psi) + y_ * np.cos(psi)

    alpha_x = np.zeros_like(X)
    alpha_y = np.zeros_like(X)

    for i in range(len(X)):
        if (x_rot[i] ** 2 / a**2) + (y_rot[i] ** 2 / b**2) <= 1:
            _ax, _ay = alpha_in_es_single(x_[i], y_[i], a, q, psi, sigma_0)
        else:
            _ax, _ay = alpha_ext_es_single(x_[i], y_[i], a, q, psi, sigma_0)
        alpha_x[i] = _ax
        alpha_y[i] = _ay

    return alpha_x, alpha_y


@numba.njit(cache=True)
def alpha_es_single(X, Y, a, q, psi, sigma_0, center_x, center_y):
    """Lensing deflection angle.

    :param a: float, semi-major axis, must be positive
    :param b: float, semi-minor axis, must be positive
    :param psi: float, orientation in radian
    :param sigma_0: float, surface mass density, must be positive
    :param center_x: float, center on the x axis
    :param center_y: float, center on the y axis
    """

    # NOTE: X,Y are specified as 2D np.ndarray

    b = a * q

    x_ = X - center_x
    y_ = Y - center_y
    x_rot = x_ * np.cos(psi) + y_ * np.sin(psi)
    y_rot = -x_ * np.sin(psi) + y_ * np.cos(psi)

    m, n = X.shape
    alpha_x = np.zeros_like(X)
    alpha_y = np.zeros_like(X)

    for i in range(m):
        for j in range(n):
            if (x_rot[i, j] ** 2 / a**2) + (y_rot[i, j] ** 2 / b**2) <= 1:
                _ax, _ay = alpha_in_es_single(x_[i, j], y_[i, j], a, q, psi, sigma_0)
            else:
                _ax, _ay = alpha_ext_es_single(x_[i, j], y_[i, j], a, q, psi, sigma_0)
            alpha_x[i, j] = _ax
            alpha_y[i, j] = _ay

    return alpha_x, alpha_y


#################################
## Elliptical slice set plus shear


@numba.njit(cache=True)
def alpha_es_set_shear_0d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    # 6 columns: s0, a, q, phi(rad), x0, y0
    alpha_x = 0
    alpha_y = 0
    for i in essparam:
        s0, a, q, phi, x0, y0 = i
        _ax, _ay = alpha_es_single_0d(x, y, a, q, phi, s0, x0, y0)
        alpha_x += _ax
        alpha_y += _ay
    fx2, fy2 = alpha_shear(x, y, gamma1, gamma2, ra_0, dec_0)
    return alpha_x + fx2, alpha_y + fy2


@numba.njit(cache=True)
def alpha_es_set_shear_1d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    # 6 columns: s0, a, q, phi(rad), x0, y0
    alpha_x = np.zeros_like(x)
    alpha_y = np.zeros_like(x)
    for i in essparam:
        s0, a, q, phi, x0, y0 = i
        _ax, _ay = alpha_es_single_1d(x, y, a, q, phi, s0, x0, y0)
        alpha_x += _ax
        alpha_y += _ay
    fx2, fy2 = alpha_shear(x, y, gamma1, gamma2, ra_0, dec_0)
    return alpha_x + fx2, alpha_y + fy2


@numba.njit(cache=True)
def alpha_es_set_shear(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    # 6 columns: s0, a, q, phi(rad), x0, y0
    alpha_x = np.zeros_like(x)
    alpha_y = np.zeros_like(x)
    for i in essparam:
        s0, a, q, phi, x0, y0 = i
        _ax, _ay = alpha_es_single(x, y, a, q, phi, s0, x0, y0)
        alpha_x += _ax
        alpha_y += _ay
    fx2, fy2 = alpha_shear(x, y, gamma1, gamma2, ra_0, dec_0)
    return alpha_x + fx2, alpha_y + fy2


@numba.njit(cache=True)
def hessian_es_set_shear_0d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    f_xx, f_xy, f_yx, f_yy = 0, 0, 0, 0
    for i in essparam:
        s0, a, q, phi, x0, y0 = i
        _fxx, _fxy, _fyx, _fyy = hessian_es_single_0d(x, y, a, q, phi, s0, x0, y0)
        f_xx += _fxx
        f_xy += _fxy
        f_yx += _fyx
        f_yy += _fyy
    fxx2, fxy2, fyx2, fyy2 = hessian_shear(x, y, gamma1, gamma2, ra_0, dec_0)
    return f_xx + fxx2, f_xy + fxy2, f_yx + fyx2, f_yy + fyy2


@numba.njit(cache=True)
def hessian_es_set_shear_1d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    f_xx = np.zeros_like(x)
    f_xy = np.zeros_like(x)
    f_yx = np.zeros_like(x)
    f_yy = np.zeros_like(x)
    for i in essparam:
        s0, a, q, phi, x0, y0 = i
        _fxx, _fxy, _fyx, _fyy = hessian_es_single_1d(x, y, a, q, phi, s0, x0, y0)
        f_xx += _fxx
        f_xy += _fxy
        f_yx += _fyx
        f_yy += _fyy
    fxx2, fxy2, fyx2, fyy2 = hessian_shear(x, y, gamma1, gamma2, ra_0, dec_0)
    return f_xx + fxx2, f_xy + fxy2, f_yx + fyx2, f_yy + fyy2


@numba.njit(cache=True)
def hessian_es_set_shear(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    f_xx = np.zeros_like(x)
    f_xy = np.zeros_like(x)
    f_yx = np.zeros_like(x)
    f_yy = np.zeros_like(x)
    for i in essparam:
        s0, a, q, phi, x0, y0 = i
        _fxx, _fxy, _fyx, _fyy = hessian_es_single(x, y, a, q, phi, s0, x0, y0)
        f_xx += _fxx
        f_xy += _fxy
        f_yx += _fyx
        f_yy += _fyy
    fxx2, fxy2, fyx2, fyy2 = hessian_shear(x, y, gamma1, gamma2, ra_0, dec_0)
    return f_xx + fxx2, f_xy + fxy2, f_yx + fyx2, f_yy + fyy2


@numba.njit(cache=True)
def muinv_es_set_shear_0d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    f_xx, f_xy, f_yx, f_yy = hessian_es_set_shear_0d(
        x, y, essparam, gamma1, gamma2, ra_0, dec_0
    )
    muinv = (1 - f_xx) * (1 - f_yy) - f_xy * f_yx
    return muinv


@numba.njit(cache=True)
def muinv_es_set_shear_1d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    f_xx, f_xy, f_yx, f_yy = hessian_es_set_shear_1d(
        x, y, essparam, gamma1, gamma2, ra_0, dec_0
    )
    muinv = (1 - f_xx) * (1 - f_yy) - f_xy * f_yx
    return muinv


@numba.njit(cache=True)
def muinv_map_es_set_shear(X, Y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    f_xx, f_xy, f_yx, f_yy = hessian_es_set_shear(
        X, Y, essparam, gamma1, gamma2, ra_0, dec_0
    )
    muinv = (1 - f_xx) * (1 - f_yy) - f_xy * f_yx
    return muinv


def findCC_es_set_shear(essparam, gamma1, gamma2, ra_0=0, dec_0=0, _min=-2, res=0.005):

    # -2 ~ 2, r=0.005
    N = int(-2 * _min / res)
    X, Y = np.meshgrid(np.arange(N), np.arange(N))
    X = X * res + _min + res / 2
    Y = Y * res + _min + res / 2

    muinv = muinv_map_es_set_shear(X, Y, essparam, gamma1, gamma2, ra_0, dec_0)

    # crit_x, crit_y = get_crit_muinv(muinv, X, Y)

    paths = find_contours(muinv, 0.0)

    crit_x = []
    crit_y = []

    for i, v in enumerate(paths):
        # x, y changed because of skimage conventions
        crit_x_points = v[:, 1] * res + _min + res / 2
        crit_y_points = v[:, 0] * res + _min + res / 2

        crit_x.extend(crit_x_points)
        crit_y.extend(crit_y_points)

    crit_x = np.asarray(crit_x)
    crit_y = np.asarray(crit_y)
    ax, ay = alpha_es_set_shear_1d(
        crit_x, crit_y, essparam, gamma1, gamma2, ra_0, dec_0
    )
    caus_x = crit_x - ax
    caus_y = crit_y - ay

    return crit_x, crit_y, caus_x, caus_y


def findCC_IEVMP(
    essparam,
    gamma1,
    gamma2,
    theta_E_p,
    q_p,
    theta_q_p,
    m3,
    phi3,
    m4,
    phi4,
    ra_0=0,
    dec_0=0,  # for shear
    xc=0,
    yc=0,  # for MP
    _min=-2,
    res=0.005,
):

    phi_EPL_p = np.deg2rad((theta_q_p + 90.0) % 180.0 - 90.0)

    # -1.2 ~ 1.2, r=0.003
    N = int(-2 * _min / res)
    X, Y = np.meshgrid(np.arange(N), np.arange(N))
    X = X * res + _min + res / 2
    Y = Y * res + _min + res / 2
    f_xx, f_xy, f_yx, f_yy = hessian_es_set_shear(
        X, Y, essparam, gamma1, gamma2, ra_0, dec_0
    )
    fxx_mp, fxy_mp, fyx_mp, fyy_mp = LensModel(
        lens_model_list=['MULTIPOLE', 'MULTIPOLE']
    ).hessian(
        X,
        Y,
        kwargs=[
            {
                "m": 3,
                "a_m": m3 * theta_E_p / np.sqrt(q_p),
                "phi_m": phi3 + phi_EPL_p,
                "center_x": xc,
                "center_y": yc,
            },
            {
                "m": 4,
                "a_m": m4 * theta_E_p / np.sqrt(q_p),
                "phi_m": phi4 + phi_EPL_p,
                "center_x": xc,
                "center_y": yc,
            },
        ],
    )
    f_xx += fxx_mp
    f_yy += fyy_mp
    f_xy += fxy_mp
    f_yx += fyx_mp
    muinv = (1 - f_xx) * (1 - f_yy) - f_xy * f_yx

    # from .utils import get_crit_muinv

    # return get_crit_muinv(muinv, X, Y)

    paths = find_contours(muinv, 0.0)

    crit_x = []
    crit_y = []

    for i, v in enumerate(paths):
        # x, y changed because of skimage conventions
        crit_x_points = v[:, 1] * res + _min + res / 2
        crit_y_points = v[:, 0] * res + _min + res / 2

        crit_x.extend(crit_x_points)
        crit_y.extend(crit_y_points)

    return (
        np.asarray(crit_x),
        np.asarray(crit_y),
    )


def muinv_IEVMP_1d(x, y, essparam, gamma1, gamma2, kw_mp, ra_0=0, dec_0=0):
    f_xx, f_xy, f_yx, f_yy = hessian_es_set_shear_1d(
        x, y, essparam, gamma1, gamma2, ra_0, dec_0
    )
    fxx_mp, fxy_mp, fyx_mp, fyy_mp = LensModel(
        lens_model_list=['MULTIPOLE', 'MULTIPOLE']
    ).hessian(x, y, kwargs=kw_mp)
    f_xx += fxx_mp
    f_yy += fyy_mp
    f_xy += fxy_mp
    f_yx += fyx_mp
    muinv = (1 - f_xx) * (1 - f_yy) - f_xy * f_yx
    return muinv


def rayshoot_IEV_0d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    _ax, _ay = alpha_es_set_shear_0d(x, y, essparam, gamma1, gamma2, ra_0, dec_0)
    return x - _ax, y - _ay


def rayshoot_IEV_1d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    _ax, _ay = alpha_es_set_shear_1d(x, y, essparam, gamma1, gamma2, ra_0, dec_0)
    return x - _ax, y - _ay


def rayshoot_IEV_2d(x, y, essparam, gamma1, gamma2, ra_0=0, dec_0=0):
    _ax, _ay = alpha_es_set_shear(x, y, essparam, gamma1, gamma2, ra_0, dec_0)
    return x - _ax, y - _ay


def rayshoot_IEVMP_0d(x, y, essparam, gamma1, gamma2, kw_mp, ra_0=0, dec_0=0):
    _ax1, _ay1 = alpha_es_set_shear_0d(x, y, essparam, gamma1, gamma2, ra_0, dec_0)
    _ax2, _ay2 = LensModel(lens_model_list=['MULTIPOLE', 'MULTIPOLE']).alpha(
        x, y, kwargs=kw_mp
    )
    return x - _ax1 - _ax2, y - _ay1 - _ay2


def rayshoot_IEVMP_1d(x, y, essparam, gamma1, gamma2, kw_mp, ra_0=0, dec_0=0):
    _ax1, _ay1 = alpha_es_set_shear_1d(x, y, essparam, gamma1, gamma2, ra_0, dec_0)
    _ax2, _ay2 = LensModel(lens_model_list=['MULTIPOLE', 'MULTIPOLE']).alpha(
        x, y, kwargs=kw_mp
    )
    return x - _ax1 - _ax2, y - _ay1 - _ay2


def rayshoot_IEVMP_2d(x, y, essparam, gamma1, gamma2, kw_mp, ra_0=0, dec_0=0):
    _ax1, _ay1 = alpha_es_set_shear(x, y, essparam, gamma1, gamma2, ra_0, dec_0)
    _ax2, _ay2 = LensModel(lens_model_list=['MULTIPOLE', 'MULTIPOLE']).alpha(
        x, y, kwargs=kw_mp
    )
    return x - _ax1 - _ax2, y - _ay1 - _ay2


def kappa_es_set(X, Y, params):
    kappa = np.zeros_like(X)
    for i in params:
        kappa[ellipse(X, Y, i[3], i[1], i[2], i[4], i[5]) <= 1] += i[0]
    return kappa
