import numpy as np
import lenstronomy.Util.util as util
from lenstronomy.Util.image_util import findOverlap
from lenstronomy.LensModel.lens_model import LensModel


from .MyElliSLICE import (
    rayshoot_IEV_1d,
    rayshoot_IEV_0d,
    hessian_es_set_shear_0d,
    rayshoot_IEVMP_1d,
    rayshoot_IEVMP_0d,
)


def imgpos_IEV(
    xs,
    ys,
    essparam,
    gamma1,
    gamma2,
    ra_0=0,
    dec_0=0,
    min_distance=0.1,
    search_window=4,
    precision_lim=1e-10,
    nmax=200,
    verbose=False,
    x_center=0,
    y_center=0,
):
    ##### find init
    numPix = int(round(search_window / min_distance) + 0.5)
    x_grid, y_grid = util.make_grid(numPix, min_distance)
    x_grid += x_center
    y_grid += y_center
    # ray-shoot to find the relative distance to the required source position for each grid point
    _xs, _ys = rayshoot_IEV_1d(x_grid, y_grid, essparam, gamma1, gamma2, ra_0, dec_0)
    absxs = np.hypot(_xs - xs, _ys - ys)
    x_init, y_init, _ = util.local_minima_2d(absxs, x_grid, y_grid)
    if verbose:
        print(f'Number of initial guess: {len(x_init)}')

    xi = np.zeros_like(x_init)
    yi = np.zeros_like(x_init)
    precision = np.zeros_like(x_init)
    for i in range(len(x_init)):
        x0, y0 = x_init[i], y_init[i]
        x_, y_, delta, nit = _nr_iev(
            x0, y0, xs, ys, essparam, gamma1, gamma2, ra_0, dec_0, precision_lim, nmax
        )
        xi[i] = x_
        yi[i] = y_
        precision[i] = delta
        if verbose:
            print(f'init {i+1}, solution found, nit={nit}, precision={delta:.4e}')
    # only select iterative results that match the precision limit
    xi = xi[precision <= precision_lim]
    yi = yi[precision <= precision_lim]
    # find redundant solutions within the min_distance criterion
    xi, yi = findOverlap(xi, yi, min_distance)
    return xi, yi


def _nr_iev(
    x0,
    y0,
    xs,
    ys,
    essparam,
    gamma1,
    gamma2,
    ra_0=0,
    dec_0=0,
    precision_lim=1e-10,
    nmax=200,
):
    nit = 0
    x = np.array([x0, y0])
    xs0, ys0 = rayshoot_IEV_0d(x[0], x[1], essparam, gamma1, gamma2, ra_0, dec_0)
    delta = np.hypot(xs0 - xs, ys0 - ys)
    while delta > precision_lim and nit < nmax:
        fxx, fxy, fyx, fyy = hessian_es_set_shear_0d(
            x[0], x[1], essparam, gamma1, gamma2, ra_0, dec_0
        )
        invJ = np.linalg.inv([[1.0 - fxx, -fxy], [-fyx, 1.0 - fyy]])
        du = np.array([xs0 - xs, ys0 - ys])
        x = x - invJ @ du
        nit += 1
        xs0, ys0 = rayshoot_IEV_0d(x[0], x[1], essparam, gamma1, gamma2, ra_0, dec_0)
        delta = np.hypot(xs0 - xs, ys0 - ys)
    return x[0], x[1], delta, nit


def imgpos_IEVMP(
    xs,
    ys,
    essparam,
    gamma1,
    gamma2,
    kw_mp,
    ra_0=0,
    dec_0=0,
    min_distance=0.1,
    search_window=4,
    precision_lim=1e-10,
    nmax=200,
    verbose=False,
    x_center=0,
    y_center=0,
):
    ##### find init
    numPix = int(round(search_window / min_distance) + 0.5)
    x_grid, y_grid = util.make_grid(numPix, min_distance)
    x_grid += x_center
    y_grid += y_center
    # ray-shoot to find the relative distance to the required source position for each grid point
    _xs, _ys = rayshoot_IEVMP_1d(
        x_grid, y_grid, essparam, gamma1, gamma2, kw_mp, ra_0, dec_0
    )
    absxs = np.hypot(_xs - xs, _ys - ys)
    x_init, y_init, _ = util.local_minima_2d(absxs, x_grid, y_grid)
    if verbose:
        print(f'Number of initial guess: {len(x_init)}')

    xi = np.zeros_like(x_init)
    yi = np.zeros_like(x_init)
    precision = np.zeros_like(x_init)
    for i in range(len(x_init)):
        x0, y0 = x_init[i], y_init[i]
        x_, y_, delta, nit = _nr_ievmp(
            x0,
            y0,
            xs,
            ys,
            essparam,
            gamma1,
            gamma2,
            kw_mp,
            ra_0,
            dec_0,
            precision_lim,
            nmax,
        )
        xi[i] = x_
        yi[i] = y_
        precision[i] = delta
        if verbose:
            print(f'init {i+1}, solution found, nit={nit}, precision={delta:.4e}')
    # only select iterative results that match the precision limit
    xi = xi[precision <= precision_lim]
    yi = yi[precision <= precision_lim]
    # find redundant solutions within the min_distance criterion
    xi, yi = findOverlap(xi, yi, min_distance)
    return xi, yi


def _nr_ievmp(
    x0,
    y0,
    xs,
    ys,
    essparam,
    gamma1,
    gamma2,
    kw_mp,
    ra_0=0,
    dec_0=0,
    precision_lim=1e-10,
    nmax=200,
):
    nit = 0
    lmmp = LensModel(lens_model_list=['MULTIPOLE', 'MULTIPOLE'])
    x = np.array([x0, y0])
    xs0, ys0 = rayshoot_IEVMP_0d(
        x[0], x[1], essparam, gamma1, gamma2, kw_mp, ra_0, dec_0
    )
    delta = np.hypot(xs0 - xs, ys0 - ys)
    while delta > precision_lim and nit < nmax:
        fxx, fxy, fyx, fyy = hessian_es_set_shear_0d(
            x[0], x[1], essparam, gamma1, gamma2, ra_0, dec_0
        )

        fxx_mp, fxy_mp, fyx_mp, fyy_mp = lmmp.hessian(x[0], x[1], kwargs=kw_mp)
        fxx += fxx_mp
        fyy += fyy_mp
        fxy += fxy_mp
        fyx += fyx_mp

        invJ = np.linalg.inv([[1.0 - fxx, -fxy], [-fyx, 1.0 - fyy]])
        du = np.array([xs0 - xs, ys0 - ys])
        x = x - invJ @ du
        nit += 1
        xs0, ys0 = rayshoot_IEVMP_0d(
            x[0], x[1], essparam, gamma1, gamma2, kw_mp, ra_0, dec_0
        )
        delta = np.hypot(xs0 - xs, ys0 - ys)
    return x[0], x[1], delta, nit
