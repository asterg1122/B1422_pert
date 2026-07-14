import numpy as np

import copy

from lenstronomy.Util.param_util import (
    phi_q2_ellipticity,
    ellipticity2phi_q,
    shear_polar2cartesian,
    shear_cartesian2polar,
)

### NOTE: ESS: [ kappa, sma, q, PA(rad), xc, yc ]


def ptrans(param, ppol=True, lc=False, epl=False):
    '''
    ppol: param is polar or cart,
    lc: have lens center,
    epl: have epl slope
    '''
    res = copy.deepcopy(param)
    # convert q, theta_q
    if ppol:
        res[1], res[2] = phi_q2_ellipticity(np.deg2rad(param[2]), param[1])
    else:
        res[2], res[1] = ellipticity2phi_q(param[1], param[2])
        res[2] = np.rad2deg(res[2])
    ig1, ig2 = 3, 4
    if lc:
        ig1 += 2
        ig2 += 2
    if epl:
        ig1 += 1
        ig2 += 1
    if ppol:
        res[ig1], res[ig2] = shear_polar2cartesian(np.deg2rad(param[ig2]), param[ig1])
    else:
        res[ig2], res[ig1] = shear_cartesian2polar(param[ig1], param[ig2])
        res[ig2] = np.rad2deg(res[ig2])
    return res


def to_kwarg_bkg_epl(param, ppol=True):
    if ppol:
        res = ptrans(param, ppol, lc=False, epl=True)
    else:
        res = param
    theta_E_p, e1_p, e2_p, slope_p, g1_p, g2_p = res
    _kl = [
        {
            'theta_E': theta_E_p,
            'e1': e1_p,
            'e2': e2_p,
            'center_x': 0.0,
            'center_y': 0.0,
            'gamma': slope_p,
        },
        {'ra_0': 0.0, 'dec_0': 0.0, 'gamma1': g1_p, 'gamma2': g2_p},
    ]
    return _kl


def to_MPkwarg_EPL(param, m3, phi3, m4, phi4, xc=0.0, yc=0.0, ppol=True):
    if ppol:
        res = ptrans(param, ppol, lc=False, epl=True)
    else:
        res = param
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
    return kwargs


def to_eskwarg_IEV_EPL(
    theta_E_p,
    q_p,
    theta_q_p,
    slope_p,
    _type,
    sma_arcsec,
    _pa_arr_deg=None,
    PAprin_deg=None,
    _q_arr=None,
    qprin=None,
    xc=0.0,
    yc=0.0,
    clip_min=0.2,
):
    kwargs = []
    es_sie = []
    if _type == 'PAv+Qv':
        ## IEV
        kappa_last = 0
        for i in range(len(sma_arcsec) - 1, -1, -1):
            _q = np.clip(q_p + _q_arr[i] - qprin, clip_min, 0.999)
            kappa_this = (
                (theta_E_p / (np.sqrt(_q) * sma_arcsec[i])) ** (slope_p - 1)
                * (3 - slope_p)
                / 2
            )

            if kappa_this - kappa_last <= 0:
                continue
            kwargs.append(
                {
                    "sigma_0": kappa_this - kappa_last,
                    "a": sma_arcsec[i],
                    "b": sma_arcsec[i] * _q,
                    "psi": np.deg2rad((theta_q_p + _pa_arr_deg[i] - PAprin_deg) % 180),
                    "center_x": xc,
                    "center_y": yc,
                }
            )
            es_sie.append(
                [
                    kappa_this - kappa_last,
                    sma_arcsec[i],
                    _q,
                    np.deg2rad((theta_q_p + _pa_arr_deg[i] - PAprin_deg) % 180),
                    xc,
                    yc,
                ]
            )
            kappa_last = kappa_this
    elif _type == 'Qv':
        ## IEV
        kappa_last = 0
        for i in range(len(sma_arcsec) - 1, -1, -1):
            _q = np.clip(q_p + _q_arr[i] - qprin, clip_min, 0.999)
            kappa_this = (
                (theta_E_p / (np.sqrt(_q) * sma_arcsec[i])) ** (slope_p - 1)
                * (3 - slope_p)
                / 2
            )

            if kappa_this - kappa_last <= 0:
                continue
            kwargs.append(
                {
                    "sigma_0": kappa_this - kappa_last,
                    "a": sma_arcsec[i],
                    "b": sma_arcsec[i] * _q,
                    "psi": np.deg2rad(theta_q_p),
                    "center_x": xc,
                    "center_y": yc,
                }
            )
            es_sie.append(
                [
                    kappa_this - kappa_last,
                    sma_arcsec[i],
                    _q,
                    np.deg2rad(theta_q_p),
                    xc,
                    yc,
                ]
            )
            kappa_last = kappa_this
    elif _type == 'PAv':
        ## IEV
        kappa_last = 0
        for i in range(len(sma_arcsec) - 1, -1, -1):
            kappa_this = (
                (theta_E_p / (np.sqrt(q_p) * sma_arcsec[i])) ** (slope_p - 1)
                * (3 - slope_p)
                / 2
            )

            kwargs.append(
                {
                    "sigma_0": kappa_this - kappa_last,
                    "a": sma_arcsec[i],
                    "b": sma_arcsec[i] * q_p,
                    "psi": np.deg2rad((theta_q_p + _pa_arr_deg[i] - PAprin_deg) % 180),
                    "center_x": xc,
                    "center_y": yc,
                }
            )
            es_sie.append(
                [
                    kappa_this - kappa_last,
                    sma_arcsec[i],
                    q_p,
                    np.deg2rad((theta_q_p + _pa_arr_deg[i] - PAprin_deg) % 180),
                    xc,
                    yc,
                ]
            )
            kappa_last = kappa_this
    return np.asarray(es_sie), kwargs


# %%
def to_eskwarg_IEVMP_EPL(
    theta_E_p,
    q_p,
    theta_q_p,
    slope_p,
    g1_p,
    g2_p,
    _type,
    sma_arcsec,
    _pa_arr_deg=None,
    PAprin_deg=None,
    _q_arr=None,
    qprin=None,
    m3=0.0,
    phi3=0.0,
    m4=0.0,
    phi4=0.0,
    xc=0.0,
    yc=0.0,
    clip_min=0.2,
):
    if _type == 'm3+m4+PAv+Qv':
        _type_iev = 'PAv+Qv'
    elif _type == 'm3+m4+PAv':
        _type_iev = 'PAv'
    elif _type == 'm3+m4+Qv':
        _type_iev = 'Qv'

    es_sie, kwargs = to_eskwarg_IEV_EPL(
        theta_E_p,
        q_p,
        theta_q_p,
        slope_p,
        _type_iev,
        sma_arcsec,
        _pa_arr_deg,
        PAprin_deg,
        _q_arr,
        qprin,
        xc,
        yc,
        clip_min=clip_min,
    )

    phi_EPL_p = np.deg2rad((theta_q_p + 90.0) % 180.0 - 90.0)

    ## MP
    # m3
    kwargs.append(
        {
            "m": 3,
            "a_m": m3 * theta_E_p / np.sqrt(q_p),
            "phi_m": phi3 + phi_EPL_p,
            "center_x": xc,
            "center_y": yc,
        }
    )
    # m4
    kwargs.append(
        {
            "m": 4,
            "a_m": m4 * theta_E_p / np.sqrt(q_p),
            "phi_m": phi4 + phi_EPL_p,
            "center_x": xc,
            "center_y": yc,
        }
    )
    ## SHEAR
    kwargs.append({'ra_0': 0, 'dec_0': 0, 'gamma1': g1_p, 'gamma2': g2_p})

    return np.asarray(es_sie), kwargs
