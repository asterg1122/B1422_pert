import numpy as np
import matplotlib.pyplot as plt

from astropy.cosmology import Planck15
from astropy import units, constants

import numba

from pathlib import Path

import multiprocessing
import multiprocessing.pool

import pandas as pd

import sys

if len(sys.argv) < 2:
    sys.stderr.write('Please provide one or more snapNum(s)\n')
    sys.exit(1)

snap_list = [int(i) for i in sys.argv[1:]]


# two small helper functions
def lum2mag(lum):
    return -2.5 * np.log10(lum)


def mag2lum(mag):
    return 10 ** (-0.4 * mag)


##### SPH table and functions
def SPHWeight(u):  # Cubic Spline Kernel (Monaghan 1992)
    u2 = u * u
    sqr1 = np.sqrt(1.0 - u2)
    sqr4 = np.sqrt(4.0 - u2)

    if u < 1e-6:
        u = 1e-6

    if u >= 2.0:
        w = 0.0
    else:  #  Integral to give 3/(4*pi*hsml**3),no need renormalization??
        # Projected 3D SPH kernel for 2D field smoothing (Li guoliang 2006) */
        if u <= 1.0:
            w = (
                -(8 + 52 * u2) * sqr1
                + (16 + 26 * u2) * sqr4
                - 9 * u2 * u2 * np.log(u)
                + 3 * u2 * (16 + 4 * u2) * np.log(1 + sqr1)
                - 3 * u2 * (16 + u2) * np.log(2 + sqr4)
            )
        else:
            w = (
                2 * sqr4 * (8 + 13 * u2)
                + 3 * u2 * (16 + u2) * np.log(u)
                - 3 * u2 * (16 + u2) * np.log(2 + sqr4)
            )

        w = 0.0625 * w / np.pi

        """
        # 3D SPH kernel below: Cubic Spline Kernel (Monaghan 1992) 
        if u <= 1:
            w=(1.0-1.5*u**2*(1.0-u/2.0))
        else:
            w=0.25*(2-u)**3
        """
    return w


# bulid up SPH table
N_sph = 300
res_sph = 2.0 / (N_sph - 1)
SPHVec = np.zeros(N_sph)
for i in range(N_sph):
    u = i * res_sph
    SPHVec[i] = SPHWeight(u)


# SPH - lookup table
@numba.njit
def SPH_lookup(u):
    if u >= 2.0:
        w = 0.0
    else:
        ii = int(u / res_sph)
        iu = u / res_sph
        A = ii + 1 - iu
        B = iu - ii
        w = A * SPHVec[ii] + B * SPHVec[ii + 1]
    return w


@numba.njit
def CalcDens_SPH(xp, yp, hsml, mass, Rmesh, Nmesh):
    # This subroutine is to scatter particles onto a 2D density field,
    # smoothing using a SPH algorithm with projected 3D SPH kernel.
    # Rmesh is the *half* size of the mesh,
    # Nmesh is the number of bins per side.
    # xp, yp, zp are arrays that
    # keep their positions. X and Y are axes of the 2D field, Z direction
    # is the projection direction, zp is not needed for this calculation.

    Ncr = 30  # "critical" number of cells
    Np = len(xp)
    assert (
        len(yp) == Np and len(hsml) == Np and len(mass) == Np
    ), 'inconsistent particle number'

    res_mesh = 2.0 * Rmesh / Nmesh
    SQR_step = res_mesh**2

    SPHMesh = np.zeros((Nmesh, Nmesh))  # result

    for i in range(Np):
        if abs(xp[i]) >= Rmesh or abs(yp[i]) >= Rmesh:  # outside the mesh
            continue

        mi = mass[i]
        sigma2 = 1.0 / (hsml[i] ** 2)

        #  Particle location in cell
        i_t = int((xp[i] + Rmesh) / res_mesh)
        j_t = int((yp[i] + Rmesh) / res_mesh)

        #  SPH kernel applied at least to one cell
        i_l = int((xp[i] + Rmesh - 2.0 * hsml[i]) / res_mesh)
        i_u = int((xp[i] + Rmesh + 2.0 * hsml[i]) / res_mesh)
        N_buf_x = i_u - i_l + 1

        j_l = int((yp[i] + Rmesh - 2.0 * hsml[i]) / res_mesh)
        j_u = int((yp[i] + Rmesh + 2.0 * hsml[i]) / res_mesh)
        N_buf_y = j_u - j_l + 1

        N_buf_side = 0.5 * (N_buf_x + N_buf_y)

        if N_buf_side > Ncr:  #  More cells in hsml; no normalization is needed
            W_check = 0.0
            for m in range(N_buf_x):
                for n in range(N_buf_y):
                    loc_i = i_l + m
                    loc_j = j_l + n

                    if loc_i > Nmesh - 1 or loc_i < 0:
                        continue
                    if loc_j > Nmesh - 1 or loc_j < 0:
                        continue

                    R = np.sqrt(
                        ((loc_i + 0.5) * res_mesh - Rmesh - xp[i]) ** 2
                        + ((loc_j + 0.5) * res_mesh - Rmesh - yp[i]) ** 2
                    )

                    w = SPH_lookup(R / hsml[i]) * sigma2
                    W_check = W_check + w * SQR_step
                    SPHMesh[loc_i][loc_j] = SPHMesh[loc_i][loc_j] + mi * w * SQR_step
            # print(W_check)
        else:  #  Less cells in hsml; normalization is needed
            if (N_buf_x == 1) and (N_buf_y == 1):
                #  This will happen when a particle with its kernel falls entirely into a cell but its distance
                #  to the cell centre is more than 2hsml, then the only weight W_pt can be 0.0
                SPHMesh[i_t][j_t] = SPHMesh[i_t][j_t] + mi
                continue

            W_pt = 0.0
            buf = np.zeros((N_buf_x, N_buf_y))
            for m in range(N_buf_x):
                for n in range(N_buf_y):
                    loc_i = i_l + m
                    loc_j = j_l + n

                    R = np.sqrt(
                        ((loc_i + 0.5) * res_mesh - Rmesh - xp[i]) ** 2
                        + ((loc_j + 0.5) * res_mesh - Rmesh - yp[i]) ** 2
                    )

                    w = SPH_lookup(R / hsml[i]) * sigma2
                    W_pt = W_pt + w * SQR_step
                    buf[m][n] = mi * w * SQR_step

            if W_pt == 0.0:
                #  This will happen when a particle with its kernel falls entirely into a cell but its distance
                #  to the cell centre is more than 2hsml, then the only weight W_pt can be 0.0
                SPHMesh[i_t][j_t] = SPHMesh[i_t][j_t] + mi

            else:  #  W_pt!=0.0
                for m in range(N_buf_x):
                    for n in range(N_buf_y):
                        loc_i = i_l + m
                        loc_j = j_l + n

                        if loc_i > Nmesh - 1 or loc_i < 0:
                            continue
                        if loc_j > Nmesh - 1 or loc_j < 0:
                            continue

                        SPHMesh[loc_i][loc_j] = SPHMesh[loc_i][loc_j] + buf[m][n] / W_pt
    return SPHMesh.T


##### SPH table and functions


hh = 0.6774

N = 600  # inner region: 600 pixels per axis
res = 0.1  # resolution: 0.1 kpc
R = 30  # half-size of mesh: 30 kpc

assert np.isclose(res, 2 * R / N)


def SPHTask(snapNum, FID, proj, outputDir):
    data = np.load(f'../SourceSelection/RawData/snap{snapNum:03d}/RawData_{FID}.npz')
    zsnap = float(data['zsnap'])
    # arcsec2kpc = (
    #     Planck15.kpc_proper_per_arcmin(zsnap).to(units.kpc / units.arcsec).value
    # )
    # convert to kpc
    subh_x, subh_y, subh_z = data['subh_pos']
    # positions
    # ckpc/h -> kpc
    star_xyz = [
        (data['star_pos'][:, 0] - subh_x) / hh / (1 + zsnap),
        (data['star_pos'][:, 1] - subh_y) / hh / (1 + zsnap),
        (data['star_pos'][:, 2] - subh_z) / hh / (1 + zsnap),
    ]

    dm_xyz = [
        (data['dm_pos'][:, 0] - subh_x) / hh / (1 + zsnap),
        (data['dm_pos'][:, 1] - subh_y) / hh / (1 + zsnap),
        (data['dm_pos'][:, 2] - subh_z) / hh / (1 + zsnap),
    ]

    gas_xyz = [
        (data['gas_pos'][:, 0] - subh_x) / hh / (1 + zsnap),
        (data['gas_pos'][:, 1] - subh_y) / hh / (1 + zsnap),
        (data['gas_pos'][:, 2] - subh_z) / hh / (1 + zsnap),
    ]

    # distances
    # hmr_total = float(data['hmr_total']) / hh / (1 + zsnap)
    # hmr_star = float(data['hmr_star']) / hh / (1 + zsnap)
    star_stellarHsml = data['star_stellarHsml'] / hh / (1 + zsnap)
    star_subfHsml = data['star_subfHsml'] / hh / (1 + zsnap)
    dm_subfHsml = data['dm_subfHsml'] / hh / (1 + zsnap)
    gas_subfHsml = data['gas_subfHsml'] / hh / (1 + zsnap)

    # mass
    star_mass = data['star_mass'] * 1e10 / hh  # 1e10Msun/hh -> Msun
    dm_parmass = data['dm_parmass'] * 1e10 / hh
    dm_mass = dm_parmass * np.ones_like(dm_xyz[0])
    gas_mass = data['gas_mass'] * 1e10 / hh

    ## choose axes from projection!!!!
    star_1 = star_xyz[proj % 3]
    star_2 = star_xyz[(proj + 1) % 3]
    dm_1 = dm_xyz[proj % 3]
    dm_2 = dm_xyz[(proj + 1) % 3]
    gas_1 = gas_xyz[proj % 3]
    gas_2 = gas_xyz[(proj + 1) % 3]

    star_lum = mag2lum(data['star_magr']) / (res * 1000) ** 2  # to lum/pc^2
    mask_light = data['star_windFlag'] > 0  # REAL star, rather than wind phase gas

    # build up meshes!!
    light_inner = CalcDens_SPH(
        star_1[mask_light],
        star_2[mask_light],
        np.clip(star_stellarHsml, 0.5 * res, 5 * res)[mask_light],
        star_lum[mask_light],
        R,
        N,
    )

    mass_inner = CalcDens_SPH(
        np.hstack((star_1, dm_1, gas_1)),
        np.hstack((star_2, dm_2, gas_2)),
        np.hstack((star_subfHsml, dm_subfHsml, gas_subfHsml)),
        # to Msun/pc^2
        np.hstack((star_mass, dm_mass, gas_mass)) / (res * 1000) ** 2,
        R,
        N,
    )

    np.savez_compressed(
        outputDir / f'SPHData_inner_{FID}_proj{proj}.npz',
        light=light_inner,
        mass=mass_inner,
    )
    print(f'Done: SPH inner, snap{snapNum:03d}, {FID}, proj{proj}')


with multiprocessing.pool.Pool(processes=27) as pool:
    for snapNum in snap_list:
        # with open(
        #     f'../SourceSelection_new_LY/selected_ID_init_snap{snapNum:03d}.dat', 'r'
        # ) as f:
        #     lines = f.readlines()
        #     gal_list = np.asarray([int(l.strip()) for l in lines])

        outputDir = Path(f'SPHData/inner/snap{snapNum:03d}')
        outputDir.mkdir(parents=True, exist_ok=True)

        df: pd.DataFrame = pd.read_pickle(
            f'../SourceSelection/df/Sample_snap{snapNum:03d}.df'
        )

        # for FID in gal_list:
        #     for proj in [1, 2, 3]:
        for FID, proj in zip(df.fid, df.proj):
            pool.apply_async(SPHTask, args=(snapNum, FID, proj, outputDir))

    pool.close()
    pool.join()
