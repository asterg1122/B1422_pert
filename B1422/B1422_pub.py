import numpy as np
from astropy import units
from astropy.cosmology import Planck15
from lenstronomy.LensModel.lens_model import LensModel
from lenstronomy.LensModel.lens_model_extensions import LensModelExtensions
from lenstronomy.LensModel.Solver.lens_equation_solver import LensEquationSolver

import MyLensModel.MyCatSolver as mcsol
from mockfuncs import ignore_central, offset_dist

# %%
# B1422+231
zl = 0.34
zs = 3.62

cosmo = Planck15
arcsec2kpc_zl = cosmo.kpc_proper_per_arcmin(zl).to(units.kpc / units.arcsec).value

# %%
## hyper params?
swin = 2.4  # search window in LensEquationSolver, -1.2~1.2
inner_CC_thre = 0.35  # inner CC threshold for IEV
clip_min = 0.2  # minimum q of ElliSlices for clip


# %%
def sort_img(_xi, _yi):
    if len(_xi) == 4:
        _a = np.arctan2(_yi, _xi)
        _a = (_a[np.argmax(_yi)] - _a) % (2 * np.pi)
        _s = np.argsort(_a)
        _xi = _xi[_s]
        _yi = _yi[_s]
    return _xi, _yi


def get_fr(mag):
    if len(mag) != 4:
        return None
    mag = np.abs(mag)
    # return (mag / mag[1])[[0, 2, 3]]
    return (mag / mag[0])[1:]  # w.r.t. image A


# %%
##### observation: see Impey96; MERLIN
obs_x = np.array([0.329, 0.717, 1.051, -0.220])
obs_y = np.array([0.960, 0.640, -0.108, -0.164])
obs_mag = np.array([216, -221, 115, -4.5])
obs_fr = get_fr(obs_mag)

# %%
sig_config = {
    # pos only
    '10': {
        'pos': 0.010,  # position error: 10 mas
        'fr': np.ones_like(obs_fr) * np.inf,
    },
    '02': {
        'pos': 0.002,  # position error: 2 mas
        'fr': np.ones_like(obs_fr) * np.inf,
    },
    # pos+FR
    '1010': {
        'pos': 0.010,  # position error: 10 mas
        'fr': obs_fr * np.array([0.10, 0.10, 0.15]),  # 10%
    },
    '1005': {
        'pos': 0.010,  # position error: 10 mas
        'fr': obs_fr * np.array([0.05, 0.05, 0.15]),  # 5%
    },
    '1002': {
        'pos': 0.010,  # position error: 10 mas
        'fr': obs_fr * np.array([0.02, 0.02, 0.15]),  # 2%
    },
    '0202': {
        'pos': 0.002,  # position error: 2 mas
        'fr': obs_fr * np.array([0.02, 0.02, 0.15]),  # 2%
    },
    '0502': {
        'pos': 0.005,  # position error: 5 mas
        'fr': obs_fr * np.array([0.02, 0.02, 0.15]),  # 2%
    },
}

bounds_sie = [
    (0.4, 1.2),  # theta_E
    (0.4, 0.99),  # q
    (0.0, 180),  # theta_q
    # (-1, 1),  # xc
    # (-1, 1),  # yc
    (0.0, 0.3),  # gamma
    (0.0, 180),  # theta_gamma
    (-1, 1),  # xs
    (-1, 1),  # ys
]
# start point
sp_sie = np.array(
    [
        0.77001312,
        0.78485388,
        32.71305904,
        0.19330043,
        127.05245118,
        0.33637695,
        0.23192125,
    ]
)
bounds_epl = [
    (0.4, 1.2),  # theta_E
    (0.4, 0.99),  # q
    (0.0, 180),  # theta_q
    # (-1, 1),  # xc
    # (-1, 1),  # yc
    (1.5, 2.5),  # slope
    (0.0, 0.3),  # gamma
    (0.0, 180),  # theta_gamma
    (-1, 1),  # xs
    (-1, 1),  # ys
]
sp_epl = np.array(
    [
        0.77011106,
        0.78510397,
        32.70526463,
        1.9991693,
        0.19304533,
        127.05641937,
        0.33599856,
        0.23166379,
    ]
)


# %%
## prior
def chisq_ell(q, pa):

    ## light, Impey96
    ql = 0.73
    sigql = 0.13
    pal = 31
    sigpal = 15

    q0 = ql + 0.08  # light + our fig
    chi2_q = (q - q0) ** 2 / (sigql**2 + 0.06**2)
    pa0 = pal
    chi2_pa = (pa - pa0) ** 2 / (sigpal**2 + 3.5**2)
    return chi2_q + chi2_pa


# %%
def chisq_pos(xi, yi, sig):
    return np.sum((xi - obs_x) ** 2 / sig**2) + np.sum((yi - obs_y) ** 2 / sig**2)


def satisfy_crit_pos(xi, yi, sig):
    if len(xi) != 4 or len(yi) != 4:  # not quad
        return False
    return np.all(offset_dist(xi, yi, obs_x, obs_y) <= 3 * sig)


def chisq_fr(fr, sigfr):
    return np.sum((fr - obs_fr) ** 2 / sigfr**2)


def satisfy_crit_pf(xi, yi, sig, fr, sigfr):
    if (len(xi) != 4) or (len(yi) != 4) or (fr is None):  # not quad
        return False
    bool_pos = np.all(offset_dist(xi, yi, obs_x, obs_y) <= 3 * sig)
    bool_fr = np.all(np.abs(fr - obs_fr) <= 3 * sigfr)
    return bool_pos and bool_fr


# %%
# kwargs and classes in lenstronomy
lensModel_sie = LensModel(
    lens_model_list=['SIE', 'SHEAR'], z_lens=zl, z_source=zs, cosmo=cosmo
)
lensModelExt_sie = LensModelExtensions(lensModel_sie)
lensEqSol_sie = LensEquationSolver(lensModel_sie)

lensModel_epl = LensModel(
    lens_model_list=['EPL', 'SHEAR'], z_lens=zl, z_source=zs, cosmo=cosmo
)
lensModelExt_epl = LensModelExtensions(lensModel_epl)
lensEqSol_epl = LensEquationSolver(lensModel_epl)


lensModel_MP = LensModel(
    lens_model_list=['EPL_MULTIPOLE_M3M4', 'SHEAR'], z_lens=zl, z_source=zs, cosmo=cosmo
)
lensModelExt_MP = LensModelExtensions(lensModel_MP)
lensEqSol_MP = LensEquationSolver(lensModel_MP)


# %%
def findimg_MP(xs_p, ys_p, kwargs):
    xi, yi = lensEqSol_MP.image_position_lenstronomy(
        xs_p,
        ys_p,
        kwargs,
        search_window=swin,
        arrival_time_sort=False,
        num_iter_max=200,
        min_distance=0.05,
    )
    # !!!!
    xi, yi = ignore_central(xi, yi)
    xi, yi = sort_img(xi, yi)
    return xi, yi


# %%
def findimg_IEVMP(xs, ys, essparam, g1, g2, kw_mp):
    xi, yi = mcsol.imgpos_IEVMP(
        xs,
        ys,
        essparam,
        g1,
        g2,
        kw_mp,
        search_window=swin,
        min_distance=0.05,
        nmax=200,
    )
    # !!!!
    xi, yi = ignore_central(xi, yi)
    xi, yi = sort_img(xi, yi)
    return xi, yi


def findimg_IEV(xs, ys, essparam, g1, g2):
    xi, yi = mcsol.imgpos_IEV(
        xs,
        ys,
        essparam,
        g1,
        g2,
        search_window=swin,
        min_distance=0.05,
        nmax=200,
    )
    xi, yi = ignore_central(xi, yi)
    xi, yi = sort_img(xi, yi)
    return xi, yi
