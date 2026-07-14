# %%
import os

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import numpy as np
import matplotlib

matplotlib.use('agg')

import matplotlib.pyplot as plt

import pickle
from pathlib import Path
import sys
import multiprocess
import multiprocess.pool

import pandas as pd
from scipy.optimize import minimize

from lenstronomy.Util.param_util import (
    phi_q2_ellipticity,
    ellipticity2phi_q,
    shear_polar2cartesian,
    shear_cartesian2polar,
)
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver

import MyLensModel.MyElliSLICE as melslc
from mockfuncs import (
    rcusp,
    offset_dist,
    ptrans,
    list2str,
)
from mockfuncs_EPL import (
    to_kwarg_bkg_epl,
    to_MPkwarg_EPL,
    to_eskwarg_IEV_EPL,
    to_eskwarg_IEVMP_EPL,
)
from B1422_pub import (
    obs_x,
    obs_y,
    obs_fr,
    clip_min,
    inner_CC_thre,
    get_fr,
    findimg_MP,
    findimg_IEVMP,
    findimg_IEV,
    satisfy_crit_pos,
    satisfy_crit_pf,
    lensModel_MP,
    lensModelExt_MP,
    lensModelExt_epl,
    chisq_pos,
    chisq_fr,
    chisq_ell,
    sig_config,
)

##############################################################

if len(sys.argv) != 8:
    print(
        'usage: python xxx.py _type data_folder n_process err_str fr? prior? imgchi2?'
    )
    sys.exit(1)

mock_type = sys.argv[1]
data_folder = sys.argv[2]
nproc = int(sys.argv[3])
err_str = sys.argv[4]

use_fr = {'fr': True, 'pos': False}[sys.argv[5]]
use_prior = {'prior': True, 'flat': False}[sys.argv[6]]

_flag = sys.argv[7] == '1'

xc, yc = 0, 0  # fix lens center

LARGE_CHISQ = 1e10

# %%
sig = sig_config[err_str]['pos']
sigfr = sig_config[err_str]['fr']


# %%
def satisfy_crit(xi, yi, fr):
    return satisfy_crit_pf(xi, yi, sig, fr, sigfr)


# %%
from B1422_pub import bounds_epl as bounds
from B1422_pub import sp_epl as sp


# %%
#### MP
def chisq_MP(param, m3, phi3, m4, phi4):

    res = ptrans(param, ppol=True, lc=False, epl=True)
    q_p = param[1]
    theta_q_p = param[2]

    theta_E_p, e1_p, e2_p, slope_p, g1_p, g2_p, xs_p, ys_p = res

    kwargs = [
        {
            "theta_E": theta_E_p,
            "gamma": slope_p,
            "e1": e1_p,
            "e2": e2_p,
            "center_x": xc,
            "center_y": yc,
            "a3_a": m3,
            "delta_phi_m3": phi3,
            "a4_a": m4,
            "delta_phi_m4": phi4,
        },
        {'ra_0': 0, 'dec_0': 0, 'gamma1': g1_p, 'gamma2': g2_p},
    ]
    try:
        xi, yi = findimg_MP(xs_p, ys_p, kwargs)
        if len(xi) != 4:
            return LARGE_CHISQ
    except:
        return LARGE_CHISQ

    chi2 = chisq_pos(xi, yi, sig)
    if use_fr:
        mag = lensModel_MP.magnification(xi, yi, kwargs)
        chi2 += chisq_fr(get_fr(mag), sigfr)
    if use_prior:
        chi2 += chisq_ell(q_p, theta_q_p)

    return chi2


# %%
## NOTE: img pos as param
def chisq_MP_ip(param, m3, phi3, m4, phi4, imgchi2=True):
    xip = param[-8:-4]
    yip = param[-4:]
    if not satisfy_crit_pos(xip, yip, sig):
        return np.inf

    res = ptrans(param[:-8], ppol=True, lc=False, epl=True)
    q_p = param[1]
    theta_q_p = param[2]

    theta_E_p, e1_p, e2_p, slope_p, g1_p, g2_p, xs_p, ys_p = res

    kwargs = [
        {
            "theta_E": theta_E_p,
            "gamma": slope_p,
            "e1": e1_p,
            "e2": e2_p,
            "center_x": xc,
            "center_y": yc,
            "a3_a": m3,
            "delta_phi_m3": phi3,
            "a4_a": m4,
            "delta_phi_m4": phi4,
        },
        {'ra_0': 0, 'dec_0': 0, 'gamma1': g1_p, 'gamma2': g2_p},
    ]
    _xs, _ys = lensModel_MP.ray_shooting(xip, yip, kwargs)

    chi2 = 0.0

    for i in range(4):
        du = np.array([_xs[i] - xs_p, _ys[i] - ys_p])
        fxx, fxy, fyx, fyy = lensModel_MP.hessian(xip[i], yip[i], kwargs)
        mtens = np.linalg.inv([[1.0 - fxx, -fxy], [-fyx, 1.0 - fyy]])
        chi2 += du @ mtens.T @ np.diag([1.0 / sig**2, 1.0 / sig**2]) @ mtens @ du

    if imgchi2:
        chi2 += chisq_pos(xip, yip, sig)
    if use_fr:
        mag = lensModel_MP.magnification(xip, yip, kwargs)
        chi2 += chisq_fr(get_fr(mag), sigfr)
    if use_prior:
        chi2 += chisq_ell(q_p, theta_q_p)

    return chi2


# %%
def mock_MP(fid, proj, mode, m3=0, phi3=0, m4=0, phi4=0):
    assert mode in ['m3', 'm4', 'm3+m4'], 'wrong mode'
    if mode == 'm3':
        m4 = phi4 = 0
    elif mode == 'm4':
        m3 = phi3 = 0

    opt = minimize(
        lambda x: chisq_MP(x, m3, phi3, m4, phi4),
        sp,
        method='Nelder-Mead',
        bounds=bounds,
        options={
            'adaptive': True,
            'fatol': 1e-3,
            'maxiter': 5000,
            'disp': False,
        },
    )
    xs_p, ys_p = opt['x'][-2:]
    kwargs = to_MPkwarg_EPL(opt['x'], m3, phi3, m4, phi4, xc, yc, ppol=True)

    # find a successful mock
    _succ = False
    xi, yi = findimg_MP(xs_p, ys_p, kwargs)
    if satisfy_crit(xi, yi, fr=get_fr(lensModel_MP.magnification(xi, yi, kwargs))):
        _succ = True

    else:
        for _retry in range(3):

            ####
            print(
                f'{data_folder}, Retry {_retry+1}: {mode}, {fid}, proj{proj}',
                file=sys.stderr,
            )
            opt2 = minimize(
                lambda x: chisq_MP_ip(x, m3, phi3, m4, phi4, imgchi2=_flag),
                x0=list(opt.x) + list(obs_x) + list(obs_y),
                method='Nelder-Mead',
                bounds=(
                    bounds
                    + [(i - 3 * sig, i + 3 * sig) for i in obs_x]
                    + [(i - 3 * sig, i + 3 * sig) for i in obs_y]
                ),
                options={
                    'adaptive': True,
                    'fatol': 1e-3,
                    'maxiter': 5000,
                    'disp': False,
                },
            )
            opt.x = opt2.x[:-8]
            opt.fun = opt2.fun
            ####
            xs_p, ys_p = opt['x'][-2:]
            kwargs = to_MPkwarg_EPL(opt['x'], m3, phi3, m4, phi4, xc, yc, ppol=True)
            xi, yi = findimg_MP(xs_p, ys_p, kwargs)
            if satisfy_crit(
                xi, yi, fr=get_fr(lensModel_MP.magnification(xi, yi, kwargs))
            ):
                _succ = True
                break

    # get CC
    crx_mp, cry_mp, cax_mp, cay_mp = lensModelExt_MP.critical_curve_caustics(kwargs)
    crx_mp = np.hstack(crx_mp)
    cry_mp = np.hstack(cry_mp)
    cax_mp = np.hstack(cax_mp)
    cay_mp = np.hstack(cay_mp)

    crx2, cry2, cax2, cay2 = lensModelExt_epl.critical_curve_caustics(
        to_kwarg_bkg_epl(opt['x'][:-2], ppol=True)
    )
    crx2 = np.hstack(crx2)
    cry2 = np.hstack(cry2)
    cax2 = np.hstack(cax2)
    cay2 = np.hstack(cay2)

    if not _succ:
        if len(xi) != 4:
            print(
                f'{data_folder}, Fail: {mode}, {fid}, proj{proj}, param: {list2str(opt.x)}, not quad',
                file=sys.stderr,
            )
        else:
            print(
                f'{data_folder}, Fail: {mode}, {fid}, proj{proj}, param: {list2str(opt.x)}, '
                f'pos: {list2str(offset_dist(xi, yi, obs_x, obs_y)/sig)}, '
                f'FR: {list2str(np.abs(get_fr(lensModel_MP.magnification(xi, yi, kwargs))-obs_fr)/sigfr)}',
                file=sys.stderr,
            )

        ## make plots
        plt.figure(figsize=(11, 5))

        # image plane
        plt.subplot(121)
        plt.plot(
            crx2, cry2, 'o', markersize=1, label='mock EPL+$\\gamma$ critical curve'
        )
        plt.plot(crx_mp, cry_mp, 'o', markersize=1, label='mock critical curve')

        for i in range(4):
            plt.gca().add_patch(
                plt.Circle((obs_x[i], obs_y[i]), 3 * sig, fill=False, ec='k')
            )
            plt.annotate(
                chr(ord('A') + i),
                (obs_x[i], obs_y[i]),
                xytext=(5, 5),
                textcoords='offset points',
            )
        for i in range(len(xi)):
            plt.plot(xi[i], yi[i], '+')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('image plane')

        # source plane
        plt.subplot(122)
        plt.plot(cax2, cay2, 'o', markersize=1, label='mock EPL+$\\gamma$ caustics')
        plt.plot(cax_mp, cay_mp, 'o', markersize=1, label='mock caustics')
        plt.plot(xs_p, ys_p, 'o', label='mock source position')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('source plane')

        Path(f'{data_folder}/plots/{mode}').mkdir(parents=True, exist_ok=True)
        plt.savefig(
            f'{data_folder}/plots/{mode}/FAIL_{fid}_proj{proj}_{mode}.png',
            dpi=300,
            bbox_inches='tight',
        )
        plt.close()
        # save data
        data = {
            'x': xi,
            'y': yi,
            'mag': lensModel_MP.magnification(xi, yi, kwargs),
            'm3': m3,
            'phi3': phi3,
            'm4': m4,
            'phi4': phi4,
            'bkg_param': opt['x'],
            'kwargs': kwargs,
            'crx': crx_mp,
            'cry': cry_mp,
            'cax': cax_mp,
            'cay': cay_mp,
        }
        Path(f'{data_folder}/data/{mode}').mkdir(parents=True, exist_ok=True)
        with open(
            f'{data_folder}/data/{mode}/FAIL_{fid}_proj{proj}_{mode}.dat',
            'wb',
        ) as f:
            pickle.dump(data, f)
    else:
        # calculate flux (and ratio)
        mag = lensModel_MP.magnification(xi, yi, kwargs)
        flx = np.abs(mag)
        FR = get_fr(flx)
        print(
            f'{data_folder}, Accepted: {mode}, {fid}, proj{proj}, param: {list2str(opt.x)}, '
            f'pos: {list2str(offset_dist(xi, yi, obs_x, obs_y)/sig)}, '
            f'FR: {list2str(np.abs(FR-obs_fr)/sigfr)}, '
            f'Rcusp: {rcusp(mag):.4f} ',
            file=sys.stderr,
        )
        # save data
        data = {
            'x': xi,
            'y': yi,
            'mag': mag,
            'flux': flx,
            'parity': np.sign(mag),
            'FR': FR,
            'bkg_param': opt['x'],
            'kwargs': kwargs,
            'm3': m3,
            'phi3': phi3,
            'm4': m4,
            'phi4': phi4,
            'crx': crx_mp,
            'cry': cry_mp,
            'cax': cax_mp,
            'cay': cay_mp,
        }
        Path(f'{data_folder}/data/{mode}').mkdir(parents=True, exist_ok=True)
        with open(
            f'{data_folder}/data/{mode}/ACC_{fid}_proj{proj}_{mode}.dat',
            'wb',
        ) as f:
            pickle.dump(data, f)

        ## make plots
        plt.figure(figsize=(11, 5))

        # image plane
        plt.subplot(121)
        plt.plot(
            crx2, cry2, 'o', markersize=1, label='mock EPL+$\\gamma$ critical curve'
        )
        plt.plot(crx_mp, cry_mp, 'o', markersize=1, label='mock critical curve')

        for i in range(4):
            plt.gca().add_patch(
                plt.Circle((obs_x[i], obs_y[i]), 3 * sig, fill=False, ec='k')
            )
            plt.annotate(
                chr(ord('A') + i),
                (obs_x[i], obs_y[i]),
                xytext=(5, 5),
                textcoords='offset points',
            )

        for i in range(4):
            plt.plot(xi[i], yi[i], '+')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('image plane')

        # source plane
        plt.subplot(122)
        plt.plot(cax2, cay2, 'o', markersize=1, label='mock EPL+$\\gamma$ caustics')
        plt.plot(cax_mp, cay_mp, 'o', markersize=1, label='mock caustics')
        plt.plot(xs_p, ys_p, 'o', label='mock source position')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('source plane')

        Path(f'{data_folder}/plots/{mode}').mkdir(parents=True, exist_ok=True)
        plt.savefig(
            f'{data_folder}/plots/{mode}/ACC_{fid}_proj{proj}_{mode}.png',
            dpi=300,
            bbox_inches='tight',
        )
        plt.close()


# %%
#### IEVMP
def chisq_IEVMP(
    param,
    _type,
    sma_arcsec,
    _pa_arr_deg,
    PAprin_deg,
    _q_arr,
    qprin,
    m3,
    phi3,
    m4,
    phi4,
):
    res = param
    theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = res
    g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
    es_sie, kwargs = to_eskwarg_IEVMP_EPL(
        theta_E_p,
        q_p,
        theta_q_p,
        slope_p,
        g1_p,
        g2_p,
        _type,
        sma_arcsec,
        _pa_arr_deg=_pa_arr_deg,
        PAprin_deg=PAprin_deg,
        _q_arr=_q_arr,
        qprin=qprin,
        m3=m3,
        phi3=phi3,
        m4=m4,
        phi4=phi4,
        clip_min=clip_min,
    )

    _xs, _ys = melslc.rayshoot_IEVMP_1d(obs_x, obs_y, es_sie, g1_p, g2_p, kwargs[-3:-1])

    chi2 = 0.0

    for i in range(4):
        du = np.array([_xs[i] - xs_p, _ys[i] - ys_p])
        fxx, fxy, fyx, fyy = melslc.hessian_es_set_shear_0d(
            obs_x[i], obs_y[i], es_sie, g1_p, g2_p
        )
        fxx_mp, fxy_mp, fyx_mp, fyy_mp = LensModel(
            lens_model_list=['MULTIPOLE', 'MULTIPOLE']
        ).hessian(obs_x[i], obs_y[i], kwargs=kwargs[-3:-1])
        fxx += fxx_mp
        fxy += fxy_mp
        fyx += fyx_mp
        fyy += fyy_mp
        mtens = np.linalg.inv([[1.0 - fxx, -fxy], [-fyx, 1.0 - fyy]])
        chi2 += du @ mtens.T @ np.diag([1.0 / sig**2, 1.0 / sig**2]) @ mtens @ du

    if use_fr:
        mag = 1.0 / melslc.muinv_IEVMP_1d(
            obs_x, obs_y, es_sie, g1_p, g2_p, kwargs[-3:-1]
        )
        chi2 += chisq_fr(get_fr(mag), sigfr)
    if use_prior:
        chi2 += chisq_ell(q_p, theta_q_p)

    return chi2


# %%
## NOTE: img pos as param
def chisq_IEVMP_ip(
    param,
    _type,
    sma_arcsec,
    _pa_arr_deg,
    PAprin_deg,
    _q_arr,
    qprin,
    m3,
    phi3,
    m4,
    phi4,
    imgchi2=True,
):
    xip = param[-8:-4]
    yip = param[-4:]
    if not satisfy_crit_pos(xip, yip, sig):
        return np.inf

    res = param[:-8]
    theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = res
    g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
    es_sie, kwargs = to_eskwarg_IEVMP_EPL(
        theta_E_p,
        q_p,
        theta_q_p,
        slope_p,
        g1_p,
        g2_p,
        _type,
        sma_arcsec,
        _pa_arr_deg=_pa_arr_deg,
        PAprin_deg=PAprin_deg,
        _q_arr=_q_arr,
        qprin=qprin,
        m3=m3,
        phi3=phi3,
        m4=m4,
        phi4=phi4,
        clip_min=clip_min,
    )
    _xs, _ys = melslc.rayshoot_IEVMP_1d(xip, yip, es_sie, g1_p, g2_p, kwargs[-3:-1])

    chi2 = 0.0

    for i in range(4):
        du = np.array([_xs[i] - xs_p, _ys[i] - ys_p])
        fxx, fxy, fyx, fyy = melslc.hessian_es_set_shear_0d(
            xip[i], yip[i], es_sie, g1_p, g2_p
        )
        fxx_mp, fxy_mp, fyx_mp, fyy_mp = LensModel(
            lens_model_list=['MULTIPOLE', 'MULTIPOLE']
        ).hessian(xip[i], yip[i], kwargs=kwargs[-3:-1])
        fxx += fxx_mp
        fxy += fxy_mp
        fyx += fyx_mp
        fyy += fyy_mp
        mtens = np.linalg.inv([[1.0 - fxx, -fxy], [-fyx, 1.0 - fyy]])
        chi2 += du @ mtens.T @ np.diag([1.0 / sig**2, 1.0 / sig**2]) @ mtens @ du

    if imgchi2:
        chi2 += chisq_pos(xip, yip, sig)
    if use_fr:
        mag = 1.0 / melslc.muinv_IEVMP_1d(xip, yip, es_sie, g1_p, g2_p, kwargs[-3:-1])
        chi2 += chisq_fr(get_fr(mag), sigfr)
    if use_prior:
        chi2 += chisq_ell(q_p, theta_q_p)

    return chi2


# %%
def mock_IEVMP(
    fid,
    proj,
    _type,
    sma_arcsec,
    _pa_arr_deg,
    PAprin_deg,
    _q_arr,
    qprin,
    m3,
    phi3,
    m4,
    phi4,
):
    opt = minimize(
        lambda x: chisq_IEVMP(
            x,
            _type,
            sma_arcsec,
            _pa_arr_deg=_pa_arr_deg,
            PAprin_deg=PAprin_deg,
            _q_arr=_q_arr,
            qprin=qprin,
            m3=m3,
            phi3=phi3,
            m4=m4,
            phi4=phi4,
        ),
        sp,
        method='Nelder-Mead',
        bounds=bounds,
        options={
            'adaptive': True,
            'fatol': 1e-3,
            'maxiter': 5000,
            'disp': False,
        },
    )
    theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = opt['x']
    g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
    es_sie_pa_q, kwargs = to_eskwarg_IEVMP_EPL(
        theta_E_p,
        q_p,
        theta_q_p,
        slope_p,
        g1_p,
        g2_p,
        _type,
        sma_arcsec,
        _pa_arr_deg=_pa_arr_deg,
        PAprin_deg=PAprin_deg,
        _q_arr=_q_arr,
        qprin=qprin,
        m3=m3,
        phi3=phi3,
        m4=m4,
        phi4=phi4,
        clip_min=clip_min,
    )

    # find a successful mock
    _succ = False
    xi, yi = findimg_IEVMP(xs_p, ys_p, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1])
    if satisfy_crit(
        xi,
        yi,
        fr=get_fr(
            1.0 / melslc.muinv_IEVMP_1d(xi, yi, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1])
        ),
    ):
        _succ = True
    else:
        for _retry in range(3):

            ####
            print(
                f'{data_folder}, Retry {_retry+1}: {_type}, {fid}, proj{proj}',
                file=sys.stderr,
            )
            opt2 = minimize(
                lambda x: chisq_IEVMP_ip(
                    x,
                    _type,
                    sma_arcsec,
                    _pa_arr_deg=_pa_arr_deg,
                    PAprin_deg=PAprin_deg,
                    _q_arr=_q_arr,
                    qprin=qprin,
                    m3=m3,
                    phi3=phi3,
                    m4=m4,
                    phi4=phi4,
                    imgchi2=_flag,
                ),
                x0=list(opt.x) + list(obs_x) + list(obs_y),
                method='Nelder-Mead',
                bounds=(
                    bounds
                    + [(i - 3 * sig, i + 3 * sig) for i in obs_x]
                    + [(i - 3 * sig, i + 3 * sig) for i in obs_y]
                ),
                options={
                    'adaptive': True,
                    'fatol': 1e-3,
                    'maxiter': 5000,
                    'disp': False,
                },
            )
            opt.x = opt2.x[:-8]
            opt.fun = opt2.fun
            ####
            theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = (
                opt['x']
            )
            g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
            es_sie_pa_q, kwargs = to_eskwarg_IEVMP_EPL(
                theta_E_p,
                q_p,
                theta_q_p,
                slope_p,
                g1_p,
                g2_p,
                _type,
                sma_arcsec,
                _pa_arr_deg=_pa_arr_deg,
                PAprin_deg=PAprin_deg,
                _q_arr=_q_arr,
                qprin=qprin,
                m3=m3,
                phi3=phi3,
                m4=m4,
                phi4=phi4,
                clip_min=clip_min,
            )
            xi, yi = findimg_IEVMP(xs_p, ys_p, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1])
            if satisfy_crit(
                xi,
                yi,
                fr=get_fr(
                    1.0
                    / melslc.muinv_IEVMP_1d(
                        xi, yi, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1]
                    )
                ),
            ):
                _succ = True
                break

    crx2, cry2, cax2, cay2 = lensModelExt_epl.critical_curve_caustics(
        to_kwarg_bkg_epl(opt['x'][:-2], ppol=True)
    )
    crx2 = np.hstack(crx2)
    cry2 = np.hstack(cry2)
    cax2 = np.hstack(cax2)
    cay2 = np.hstack(cay2)

    # get CC
    crxpa, crypa = melslc.findCC_IEVMP(
        es_sie_pa_q,
        g1_p,
        g2_p,
        theta_E_p,
        q_p,
        theta_q_p,
        m3,
        phi3,
        m4,
        phi4,
        _min=-1.2,
        res=0.003,
    )
    caxpa, caypa = melslc.rayshoot_IEVMP_1d(
        crxpa, crypa, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1]
    )
    m_inner = np.sqrt(crxpa**2 + crypa**2) > inner_CC_thre
    caxpa_inner = caxpa[m_inner]  # inner caustics
    caypa_inner = caypa[m_inner]

    if not _succ:
        if len(xi) != 4:
            print(
                f'{data_folder}, Fail: {_type}, {fid}, proj{proj}, param: {list2str(opt.x)}, not quad',
                file=sys.stderr,
            )
        else:
            print(
                f'{data_folder}, Fail: {_type}, {fid}, proj{proj}, param: {list2str(opt.x)}, '
                f'pos: {list2str(offset_dist(xi, yi, obs_x, obs_y)/sig)}, '
                f'FR: {list2str(np.abs(get_fr(1.0/melslc.muinv_IEVMP_1d(xi, yi, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1]))-obs_fr)/sigfr)}',
                file=sys.stderr,
            )

        # make plot
        plt.figure(figsize=(11, 5))

        # image plane
        plt.subplot(121)
        plt.plot(
            crx2, cry2, 'o', markersize=1, label='mock EPL+$\\gamma$ critical curve'
        )
        plt.plot(crxpa, crypa, 'o', markersize=1, label='mock critical curve')

        for i in range(4):
            plt.gca().add_patch(
                plt.Circle((obs_x[i], obs_y[i]), 3 * sig, fill=False, ec='k')
            )
            plt.annotate(
                chr(ord('A') + i),
                (obs_x[i], obs_y[i]),
                xytext=(5, 5),
                textcoords='offset points',
            )

        for i in range(len(xi)):
            plt.plot(xi[i], yi[i], '+')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('image plane')

        # source plane
        plt.subplot(122)
        plt.plot(cax2, cay2, 'o', markersize=1, label='mock EPL+$\\gamma$ caustics')
        plt.plot(caxpa, caypa, 'o', markersize=1, label='mock caustics')
        plt.plot(xs_p, ys_p, 'o', label='mock source position')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('source plane')

        Path(f'{data_folder}/plots/{_type}').mkdir(parents=True, exist_ok=True)
        plt.savefig(
            f'{data_folder}/plots/{_type}/FAIL_{fid}_proj{proj}_{_type}.png',
            dpi=300,
            bbox_inches='tight',
        )
        plt.close()
        # save data
        data = {
            'x': xi,
            'y': yi,
            'mag': 1.0
            / melslc.muinv_IEVMP_1d(xi, yi, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1]),
            'bkg_param': opt['x'],
            'kwargs': kwargs,
            'essparam': es_sie_pa_q,
            'sma_arcsec': sma_arcsec,
            'pa_arr_deg': _pa_arr_deg,
            'pa_prin_deg': PAprin_deg,
            'q_arr': _q_arr,
            'q_prin': qprin,
            'm3': m3,
            'phi3': phi3,
            'm4': m4,
            'phi4': phi4,
            'crx': crxpa,
            'cry': crypa,
            'cax': caxpa,
            'cay': caypa,
            'cax_inner': caxpa_inner,
            'cay_inner': caypa_inner,
        }
        Path(f'{data_folder}/data/{_type}').mkdir(parents=True, exist_ok=True)
        with open(
            f'{data_folder}/data/{_type}/FAIL_{fid}_proj{proj}_{_type}.dat',
            'wb',
        ) as f:
            pickle.dump(data, f)
    else:
        # calculate flux (and ratio)
        # mag = lensModel_mock.magnification(xi, yi, kwargs) # NOTE: maybe not accurate!
        mag = 1.0 / melslc.muinv_IEVMP_1d(
            xi, yi, es_sie_pa_q, g1_p, g2_p, kwargs[-3:-1]
        )
        flx = np.abs(mag)
        FR = get_fr(flx)
        print(
            f'{data_folder}, Accepted: {_type}, {fid}, proj{proj}, param: {list2str(opt.x)}, '
            f'pos: {list2str(offset_dist(xi, yi, obs_x, obs_y)/sig)}, '
            f'FR: {list2str(np.abs(FR-obs_fr)/sigfr)}, '
            f'Rcusp: {rcusp(mag):.4f} ',
            file=sys.stderr,
        )
        # save data
        data = {
            'x': xi,
            'y': yi,
            'mag': mag,
            'flux': flx,
            'parity': np.sign(mag),
            'FR': FR,
            'bkg_param': opt['x'],
            'kwargs': kwargs,
            'essparam': es_sie_pa_q,
            'sma_arcsec': sma_arcsec,
            'pa_arr_deg': _pa_arr_deg,
            'pa_prin_deg': PAprin_deg,
            'q_arr': _q_arr,
            'q_prin': qprin,
            'm3': m3,
            'phi3': phi3,
            'm4': m4,
            'phi4': phi4,
            'crx': crxpa,
            'cry': crypa,
            'cax': caxpa,
            'cay': caypa,
            'cax_inner': caxpa_inner,
            'cay_inner': caypa_inner,
        }
        Path(f'{data_folder}/data/{_type}').mkdir(parents=True, exist_ok=True)
        with open(
            f'{data_folder}/data/{_type}/ACC_{fid}_proj{proj}_{_type}.dat',
            'wb',
        ) as f:
            pickle.dump(data, f)

        ## make plots
        plt.figure(figsize=(11, 5))

        # image plane
        plt.subplot(121)
        plt.plot(
            crx2, cry2, 'o', markersize=1, label='mock EPL+$\\gamma$ critical curve'
        )
        plt.plot(crxpa, crypa, 'o', markersize=1, label='mock critical curve')

        for i in range(4):
            plt.gca().add_patch(
                plt.Circle((obs_x[i], obs_y[i]), 3 * sig, fill=False, ec='k')
            )
            plt.annotate(
                chr(ord('A') + i),
                (obs_x[i], obs_y[i]),
                xytext=(5, 5),
                textcoords='offset points',
            )

        for i in range(4):
            plt.plot(xi[i], yi[i], '+')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('image plane')

        # source plane
        plt.subplot(122)
        plt.plot(cax2, cay2, 'o', markersize=1, label='mock EPL+$\\gamma$ caustics')
        plt.plot(caxpa, caypa, 'o', markersize=1, label='mock caustics')
        plt.plot(xs_p, ys_p, 'o', label='mock source position')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('source plane')

        Path(f'{data_folder}/plots/{_type}').mkdir(parents=True, exist_ok=True)
        plt.savefig(
            f'{data_folder}/plots/{_type}/ACC_{fid}_proj{proj}_{_type}.png',
            dpi=300,
            bbox_inches='tight',
        )
        plt.close()


# %%
#### IEV
def chisq_IEV(
    param,
    _type,
    sma_arcsec,
    _pa_arr_deg,
    PAprin_deg,
    _q_arr,
    qprin,
):
    res = param
    theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = res
    g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
    es_sie, kwargs = to_eskwarg_IEV_EPL(
        theta_E_p,
        q_p,
        theta_q_p,
        slope_p,
        _type,
        sma_arcsec,
        _q_arr=_q_arr,
        qprin=qprin,
        _pa_arr_deg=_pa_arr_deg,
        PAprin_deg=PAprin_deg,
        clip_min=clip_min,
    )

    _xs, _ys = melslc.rayshoot_IEV_1d(obs_x, obs_y, es_sie, g1_p, g2_p)

    chi2 = 0.0

    for i in range(4):
        du = np.array([_xs[i] - xs_p, _ys[i] - ys_p])
        fxx, fxy, fyx, fyy = melslc.hessian_es_set_shear_0d(
            obs_x[i], obs_y[i], es_sie, g1_p, g2_p
        )
        mtens = np.linalg.inv([[1.0 - fxx, -fxy], [-fyx, 1.0 - fyy]])
        chi2 += du @ mtens.T @ np.diag([1.0 / sig**2, 1.0 / sig**2]) @ mtens @ du

    if use_fr:
        mag = 1.0 / melslc.muinv_es_set_shear_1d(obs_x, obs_y, es_sie, g1_p, g2_p)
        chi2 += chisq_fr(get_fr(mag), sigfr)
    if use_prior:
        chi2 += chisq_ell(q_p, theta_q_p)

    return chi2


# %%
## NOTE: img pos as param
def chisq_IEV_ip(
    param,
    _type,
    sma_arcsec,
    _pa_arr_deg=None,
    PAprin_deg=None,
    _q_arr=None,
    qprin=None,
    imgchi2=True,
):
    xip = param[-8:-4]
    yip = param[-4:]
    if not satisfy_crit_pos(xip, yip, sig):
        return np.inf

    res = param[:-8]
    theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = res
    g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
    es_sie, kwargs = to_eskwarg_IEV_EPL(
        theta_E_p,
        q_p,
        theta_q_p,
        slope_p,
        _type,
        sma_arcsec,
        _q_arr=_q_arr,
        qprin=qprin,
        _pa_arr_deg=_pa_arr_deg,
        PAprin_deg=PAprin_deg,
        clip_min=clip_min,
    )

    _xs, _ys = melslc.rayshoot_IEV_1d(xip, yip, es_sie, g1_p, g2_p)

    chi2 = 0.0

    for i in range(4):
        du = np.array([_xs[i] - xs_p, _ys[i] - ys_p])
        fxx, fxy, fyx, fyy = melslc.hessian_es_set_shear_0d(
            xip[i], yip[i], es_sie, g1_p, g2_p
        )
        mtens = np.linalg.inv([[1.0 - fxx, -fxy], [-fyx, 1.0 - fyy]])
        chi2 += du @ mtens.T @ np.diag([1.0 / sig**2, 1.0 / sig**2]) @ mtens @ du

    if imgchi2:
        chi2 += chisq_pos(xip, yip, sig)
    if use_fr:
        mag = 1.0 / melslc.muinv_es_set_shear_1d(xip, yip, es_sie, g1_p, g2_p)
        chi2 += chisq_fr(get_fr(mag), sigfr)
    if use_prior:
        chi2 += chisq_ell(q_p, theta_q_p)

    return chi2


# %%
def mock_IEV(
    fid,
    proj,
    _type,
    sma_arcsec,
    _pa_arr_deg,
    PAprin_deg,
    _q_arr,
    qprin,
):
    opt = minimize(
        lambda x: chisq_IEV(
            x,
            _type=_type,
            sma_arcsec=sma_arcsec,
            _pa_arr_deg=_pa_arr_deg,
            PAprin_deg=PAprin_deg,
            _q_arr=_q_arr,
            qprin=qprin,
        ),
        sp,
        method='Nelder-Mead',
        bounds=bounds,
        options={
            'adaptive': True,
            'fatol': 1e-3,
            'maxiter': 5000,
            'disp': False,
        },
    )
    theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = opt['x']
    g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
    es_sie, _ = to_eskwarg_IEV_EPL(
        theta_E_p,
        q_p,
        theta_q_p,
        slope_p,
        _type=_type,
        sma_arcsec=sma_arcsec,
        _pa_arr_deg=_pa_arr_deg,
        PAprin_deg=PAprin_deg,
        _q_arr=_q_arr,
        qprin=qprin,
        clip_min=clip_min,
    )

    # find a successful mock
    _succ = False
    xi, yi = findimg_IEV(xs_p, ys_p, es_sie, g1_p, g2_p)
    if satisfy_crit(
        xi,
        yi,
        fr=get_fr(1.0 / melslc.muinv_es_set_shear_1d(xi, yi, es_sie, g1_p, g2_p)),
    ):
        _succ = True
    else:
        for _retry in range(3):

            ####
            print(
                f'{data_folder}, Retry {_retry+1}: {_type}, {fid}, proj{proj}',
                file=sys.stderr,
            )
            opt2 = minimize(
                lambda x: chisq_IEV_ip(
                    x,
                    _type=_type,
                    sma_arcsec=sma_arcsec,
                    _pa_arr_deg=_pa_arr_deg,
                    PAprin_deg=PAprin_deg,
                    _q_arr=_q_arr,
                    qprin=qprin,
                    imgchi2=_flag,
                ),
                x0=list(opt.x) + list(obs_x) + list(obs_y),
                method='Nelder-Mead',
                bounds=(
                    bounds
                    + [(i - 3 * sig, i + 3 * sig) for i in obs_x]
                    + [(i - 3 * sig, i + 3 * sig) for i in obs_y]
                ),
                options={
                    'adaptive': True,
                    'fatol': 1e-3,
                    'maxiter': 5000,
                    'disp': False,
                },
            )
            opt.x = opt2.x[:-8]
            opt.fun = opt2.fun
            ####
            theta_E_p, q_p, theta_q_p, slope_p, gamma_p, theta_gamma_p, xs_p, ys_p = (
                opt['x']
            )
            g1_p, g2_p = shear_polar2cartesian(np.deg2rad(theta_gamma_p), gamma_p)
            es_sie, _ = to_eskwarg_IEV_EPL(
                theta_E_p,
                q_p,
                theta_q_p,
                slope_p,
                _type=_type,
                sma_arcsec=sma_arcsec,
                _pa_arr_deg=_pa_arr_deg,
                PAprin_deg=PAprin_deg,
                _q_arr=_q_arr,
                qprin=qprin,
                clip_min=clip_min,
            )
            xi, yi = findimg_IEV(xs_p, ys_p, es_sie, g1_p, g2_p)
            if satisfy_crit(
                xi,
                yi,
                fr=get_fr(
                    1.0 / melslc.muinv_es_set_shear_1d(xi, yi, es_sie, g1_p, g2_p)
                ),
            ):
                _succ = True
                break

    crx2, cry2, cax2, cay2 = lensModelExt_epl.critical_curve_caustics(
        to_kwarg_bkg_epl(opt['x'][:-2], ppol=True)
    )
    crx2 = np.hstack(crx2)
    cry2 = np.hstack(cry2)
    cax2 = np.hstack(cax2)
    cay2 = np.hstack(cay2)

    # get CC
    crxpa, crypa, caxpa, caypa = melslc.findCC_es_set_shear(
        es_sie, g1_p, g2_p, _min=-1.2, res=0.003
    )
    m_inner = np.sqrt(crxpa**2 + crypa**2) > inner_CC_thre
    caxpa_inner = caxpa[m_inner]  # inner caustics
    caypa_inner = caypa[m_inner]

    if not _succ:
        if len(xi) != 4:
            print(
                f'{data_folder}, Fail: {_type}, {fid}, proj{proj}, param: {list2str(opt.x)}, not quad',
                file=sys.stderr,
            )
        else:
            print(
                f'{data_folder}, Fail: {_type}, {fid}, proj{proj}, param: {list2str(opt.x)}, '
                f'pos: {list2str(offset_dist(xi, yi, obs_x, obs_y)/sig)}, '
                f'FR: {list2str(np.abs(get_fr(1.0/melslc.muinv_es_set_shear_1d(xi, yi, es_sie, g1_p, g2_p))-obs_fr)/sigfr)}',
                file=sys.stderr,
            )
        # make plot
        plt.figure(figsize=(11, 5))

        # image plane
        plt.subplot(121)
        plt.plot(
            crx2, cry2, 'o', markersize=1, label='mock EPL+$\\gamma$ critical curve'
        )
        plt.plot(crxpa, crypa, 'o', markersize=1, label='mock critical curve')
        for i in range(4):
            plt.gca().add_patch(
                plt.Circle((obs_x[i], obs_y[i]), 3 * sig, fill=False, ec='k')
            )
            plt.annotate(
                chr(ord('A') + i),
                (obs_x[i], obs_y[i]),
                xytext=(5, 5),
                textcoords='offset points',
            )

        for i in range(len(xi)):
            plt.plot(xi[i], yi[i], '+')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('image plane')

        # source plane
        plt.subplot(122)
        plt.plot(cax2, cay2, 'o', markersize=1, label='mock EPL+$\\gamma$ caustics')
        plt.plot(caxpa, caypa, 'o', markersize=1, label='mock caustics')
        plt.plot(xs_p, ys_p, 'o', label='mock source position')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('source plane')

        Path(f'{data_folder}/plots/{_type}').mkdir(parents=True, exist_ok=True)
        plt.savefig(
            f'{data_folder}/plots/{_type}/FAIL_{fid}_proj{proj}_{_type}.png',
            dpi=300,
            bbox_inches='tight',
        )
        plt.close()
        # save data
        data = {
            'x': xi,
            'y': yi,
            'mag': 1.0 / melslc.muinv_es_set_shear_1d(xi, yi, es_sie, g1_p, g2_p),
            'bkg_param': opt['x'],
            'essparam': es_sie,
            'sma_arcsec': sma_arcsec,
            'pa_arr_deg': _pa_arr_deg,
            'pa_prin_deg': PAprin_deg,
            'q_arr': _q_arr,
            'q_prin': qprin,
            'crx': crxpa,
            'cry': crypa,
            'cax': caxpa,
            'cay': caypa,
            'cax_inner': caxpa_inner,
            'cay_inner': caypa_inner,
        }
        Path(f'{data_folder}/data/{_type}').mkdir(parents=True, exist_ok=True)
        with open(
            f'{data_folder}/data/{_type}/FAIL_{fid}_proj{proj}_{_type}.dat',
            'wb',
        ) as f:
            pickle.dump(data, f)
    else:
        # calculate flux (and ratio)
        mag = 1.0 / melslc.muinv_es_set_shear_1d(xi, yi, es_sie, g1_p, g2_p)
        flx = np.abs(mag)
        FR = get_fr(flx)
        print(
            f'{data_folder}, Accepted: {_type}, {fid}, proj{proj}, param: {list2str(opt.x)}, '
            f'pos: {list2str(offset_dist(xi, yi, obs_x, obs_y)/sig)}, '
            f'FR: {list2str(np.abs(FR-obs_fr)/sigfr)}, '
            f'Rcusp: {rcusp(mag):.4f} ',
            file=sys.stderr,
        )
        # save data
        data = {
            'x': xi,
            'y': yi,
            'mag': mag,
            'flux': flx,
            'parity': np.sign(mag),
            'FR': FR,
            'bkg_param': opt['x'],
            'essparam': es_sie,
            'sma_arcsec': sma_arcsec,
            'pa_arr_deg': _pa_arr_deg,
            'pa_prin_deg': PAprin_deg,
            'q_arr': _q_arr,
            'q_prin': qprin,
            'crx': crxpa,
            'cry': crypa,
            'cax': caxpa,
            'cay': caypa,
            'cax_inner': caxpa_inner,
            'cay_inner': caypa_inner,
        }
        Path(f'{data_folder}/data/{_type}').mkdir(parents=True, exist_ok=True)
        with open(
            f'{data_folder}/data/{_type}/ACC_{fid}_proj{proj}_{_type}.dat',
            'wb',
        ) as f:
            pickle.dump(data, f)

        ## make plots
        plt.figure(figsize=(11, 5))

        # image plane
        plt.subplot(121)
        plt.plot(
            crx2, cry2, 'o', markersize=1, label='mock EPL+$\\gamma$ critical curve'
        )
        plt.plot(crxpa, crypa, 'o', markersize=1, label='mock critical curve')

        for i in range(4):
            plt.gca().add_patch(
                plt.Circle((obs_x[i], obs_y[i]), 3 * sig, fill=False, ec='k')
            )
            plt.annotate(
                chr(ord('A') + i),
                (obs_x[i], obs_y[i]),
                xytext=(5, 5),
                textcoords='offset points',
            )

        for i in range(4):
            plt.plot(xi[i], yi[i], '+')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('image plane')

        # source plane
        plt.subplot(122)
        plt.plot(cax2, cay2, 'o', markersize=1, label='mock EPL+$\\gamma$ caustics')
        plt.plot(caxpa, caypa, 'o', markersize=1, label='mock caustics')
        plt.plot(xs_p, ys_p, 'o', label='mock source position')

        plt.legend()
        plt.axis('equal')
        plt.xlabel('x (arcsec)')
        plt.ylabel('y (arcsec)')
        plt.title('source plane')

        Path(f'{data_folder}/plots/{_type}').mkdir(parents=True, exist_ok=True)
        plt.savefig(
            f'{data_folder}/plots/{_type}/ACC_{fid}_proj{proj}_{_type}.png',
            dpi=300,
            bbox_inches='tight',
        )
        plt.close()


# %%
snapNum = 78
df: pd.DataFrame = pd.read_pickle(f'../MP_snap{snapNum:03d}_B1422.df')


# %%
with multiprocess.pool.Pool(processes=nproc) as pool:

    for fid, proj, m3, phi3, m4, phi4 in zip(
        df.fid, df.proj, df.m3, df.phi3, df.m4, df.phi4
    ):

        if not Path(
            f'../preprocess_res/snap{snapNum:03d}/curve_{fid}_proj{proj}.dat'
        ).exists():
            print(f'curve not exist: snap{snapNum:03d}, {fid}, {proj}')
            continue

        with open(
            f'../preprocess_res/snap{snapNum:03d}/curve_{fid}_proj{proj}.dat',
            'rb',
        ) as f:
            info = pickle.load(f)

        sma_arcsec_fine = info['sma_arcsec_fine']
        qprin = info['qprin_0812_B1422']
        PAprin_deg = info['PAprin_0812_deg_B1422']
        q_curve = info['qcurve']
        pa_curve_deg = info['PAcurve_deg']

        _q_arr = info['q_arr']
        _pa_arr_deg = info['PA_arr_deg']

        if mock_type in ['m3', 'm4', 'm3+m4']:
            pool.apply_async(
                mock_MP,
                args=(fid, proj, mock_type),
                kwds={'m3': m3, 'phi3': phi3, 'm4': m4, 'phi4': phi4},
                error_callback=lambda e: print(
                    e.__cause__,
                    file=sys.stderr,
                ),
            )

        elif mock_type in ['m3+m4+PAv+Qv', 'm3+m4+PAv', 'm3+m4+Qv']:
            pool.apply_async(
                mock_IEVMP,
                args=(
                    fid,
                    proj,
                    mock_type,
                    sma_arcsec_fine,
                    _pa_arr_deg,
                    PAprin_deg,
                    _q_arr,
                    qprin,
                    m3,
                    phi3,
                    m4,
                    phi4,
                ),
                error_callback=lambda e: print(
                    e.__cause__,
                    file=sys.stderr,
                ),
            )
        elif mock_type in ['PAv', 'Qv', 'PAv+Qv']:
            pool.apply_async(
                mock_IEV,
                args=(
                    fid,
                    proj,
                    mock_type,
                    sma_arcsec_fine,
                    _pa_arr_deg,
                    PAprin_deg,
                    _q_arr,
                    qprin,
                ),
                error_callback=lambda e: print(
                    e.__cause__,
                    file=sys.stderr,
                ),
            )

    pool.close()
    pool.join()
