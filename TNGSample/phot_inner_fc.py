import numpy as np

import pickle

from pathlib import Path

import multiprocessing
import multiprocessing.pool

import pandas as pd

from astropy.cosmology import Planck15
from astropy import units

import sys

from photutils.isophote import EllipseGeometry, Ellipse
import mgefit as mge

##############
# fc: fix center
# argv[1]: snapNum, argv[2]: nproc
##############

if len(sys.argv) != 4:
    sys.stderr.write('usage: python .py snapNum nproc type\n')
    sys.exit(1)

snapNum = int(sys.argv[1])
nproc = int(sys.argv[2])

_type = sys.argv[3]


####


hh = 0.6774

N = 600  # inner region: 600 pixels per axis
res = 0.1  # resolution: 0.1 kpc
R = 30  # half-size of mesh: 30 kpc


def fail_qcurve(iso, threshold=0.2):
    q_curve = 1 - iso.eps[iso.sma > 7.4]
    return np.any(np.abs(q_curve[1:] - q_curve[:-1]) > threshold)


def task_mass(snapNum, fid, proj, outputDir):
    data = np.load(
        f'SPHData/inner/snap{snapNum:03d}/SPHData_inner_{fid}_proj{proj}.npz'
    )
    mass_inner = data['mass']
    # init
    _f = mge.find_galaxy(mass_inner, binning=1, quiet=True)
    sma_init = _f.majoraxis
    eps_init = _f.eps
    pa_init = np.deg2rad((_f.pa - 90) % 180.0)
    if np.isclose(pa_init, 0.0, atol=1e-2):
        pa_init = np.pi / 2

    ell_mass = Ellipse(
        mass_inner,
        EllipseGeometry(
            x0=N / 2 - 0.5,
            y0=N / 2 - 0.5,
            sma=sma_init,
            eps=eps_init,
            pa=pa_init,
            fix_center=True,
            fix_eps=False,
            fix_pa=False,
        ),
    )
    iso_mass = ell_mass.fit_image(minit=50, maxit=200)

    if len(iso_mass) == 0 or fail_qcurve(iso_mass):
        print(f'fail, mass, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        sma_init = N / 8
        ell_mass = Ellipse(
            mass_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=sma_init,
                eps=eps_init,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_mass = ell_mass.fit_image(minit=50, maxit=200)

    if len(iso_mass) == 0 or fail_qcurve(iso_mass):
        print(f'fail, mass, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        sma_init = N / 6
        ell_mass = Ellipse(
            mass_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=sma_init,
                eps=eps_init,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_mass = ell_mass.fit_image(minit=50, maxit=200)

    if len(iso_mass) == 0 or fail_qcurve(iso_mass):
        print(f'fail, mass, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        sma_init = N / 4
        ell_mass = Ellipse(
            mass_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=sma_init,
                eps=eps_init,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_mass = ell_mass.fit_image(minit=50, maxit=200)

    #### extra fit
    _flag = False
    for i in range(len(iso_mass) - 2):
        if (
            iso_mass[i].sma > 7.4
            and iso_mass[i].stop_code == 0
            and iso_mass[i + 1].stop_code == 2
            and iso_mass[i + 2].stop_code == 2  # sequential
        ):
            _flag = True
            _i = iso_mass[i]
            break
    if _flag:
        print(f'extra fit, mass, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)

        ell_mass = Ellipse(
            mass_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=_i.sma,
                eps=_i.eps,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_mass_2 = ell_mass.fit_image(minit=50, maxit=200)

        if len(iso_mass_2) != 0 and np.sum(
            iso_mass_2.stop_code[iso_mass_2.sma > 7.4]
        ) < np.sum(iso_mass.stop_code[iso_mass.sma > 7.4]):
            sma_init = _i.sma
            eps_init = _i.eps
            iso_mass = iso_mass_2
        else:
            print(
                f'Not Adopted, extra fit, mass, {snapNum:03d}, {fid}, {proj}',
                file=sys.stderr,
            )
    ####

    if len(iso_mass) == 0 or fail_qcurve(iso_mass):
        print(f'finally fail, mass, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
    else:
        with open(outputDir / f'iso_{fid}_proj{proj}.dat', 'wb') as f:
            pickle.dump(
                {'init': np.array([sma_init, eps_init, pa_init]), 'iso': iso_mass}, f
            )


maxit_light = 1000


def task_light(snapNum, fid, proj, outputDir):
    data = np.load(
        f'SPHData/inner/snap{snapNum:03d}/SPHData_inner_{fid}_proj{proj}.npz'
    )
    light_inner = data['light']
    # init
    _f = mge.find_galaxy(light_inner, binning=1, quiet=True)
    sma_init = _f.majoraxis
    eps_init = _f.eps
    pa_init = np.deg2rad((_f.pa - 90) % 180.0)
    if np.isclose(pa_init, 0.0, atol=1e-2):
        pa_init = np.pi / 2

    ell_light = Ellipse(
        light_inner,
        EllipseGeometry(
            x0=N / 2 - 0.5,
            y0=N / 2 - 0.5,
            sma=sma_init,
            eps=eps_init,
            pa=pa_init,
            fix_center=True,
            fix_eps=False,
            fix_pa=False,
        ),
    )
    iso_light = ell_light.fit_image(minit=50, maxit=maxit_light)

    if len(iso_light) == 0:
        print(f'fail, light, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        sma_init = N / 12
        ell_light = Ellipse(
            light_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=sma_init,
                eps=eps_init,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_light = ell_light.fit_image(minit=50, maxit=maxit_light)

    if len(iso_light) == 0:
        print(f'fail, light, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        sma_init = N / 8
        ell_light = Ellipse(
            light_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=sma_init,
                eps=eps_init,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_light = ell_light.fit_image(minit=50, maxit=maxit_light)

    if len(iso_light) == 0:
        print(f'fail, light, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        sma_init = N / 6
        ell_light = Ellipse(
            light_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=sma_init,
                eps=eps_init,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_light = ell_light.fit_image(minit=50, maxit=maxit_light)

    if len(iso_light) == 0:
        print(f'fail, light, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        sma_init = N / 4
        ell_light = Ellipse(
            light_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=sma_init,
                eps=eps_init,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_light = ell_light.fit_image(minit=50, maxit=maxit_light)

    #### extra fit
    _flag = False
    for i in range(len(iso_light) - 2):
        if (
            iso_light[i].sma > 7.4
            and iso_light[i].stop_code == 0
            and iso_light[i + 1].stop_code == 2
            and iso_light[i + 2].stop_code == 2  # sequential
        ):
            _flag = True
            _i = iso_light[i]
            break
    if _flag:
        print(f'extra fit, light, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
        ell_light = Ellipse(
            light_inner,
            EllipseGeometry(
                x0=N / 2 - 0.5,
                y0=N / 2 - 0.5,
                sma=_i.sma,
                eps=_i.eps,
                pa=pa_init,
                fix_center=True,
                fix_eps=False,
                fix_pa=False,
            ),
        )
        iso_light_2 = ell_light.fit_image(minit=50, maxit=maxit_light)

        if len(iso_light_2) != 0 and np.sum(
            iso_light_2.stop_code[iso_light_2.sma > 7.4]
        ) < np.sum(iso_light.stop_code[iso_light.sma > 7.4]):
            sma_init = _i.sma
            eps_init = _i.eps
            iso_light = iso_light_2
        else:
            print(
                f'Not Adopted, extra fit, light, {snapNum:03d}, {fid}, {proj}',
                file=sys.stderr,
            )
    ####

    if len(iso_light) == 0:
        print(f'finally fail, light, {snapNum:03d}, {fid}, {proj}', file=sys.stderr)
    else:
        with open(outputDir / f'iso_{fid}_proj{proj}.dat', 'wb') as f:
            pickle.dump(
                {'init': np.array([sma_init, eps_init, pa_init]), 'iso': iso_light}, f
            )


with multiprocessing.pool.Pool(processes=nproc) as pool:

    df: pd.DataFrame = pd.read_pickle(f'../Sample_snap{snapNum:03d}.df')

    Path(f'inner_fc/snap{snapNum:03d}/{_type}').mkdir(parents=True, exist_ok=True)

    for fid, proj in zip(df.fid, df.proj):
        if _type == 'mass':
            pool.apply_async(
                task_mass,
                args=(snapNum, fid, proj, Path(f'inner_fc/snap{snapNum:03d}/mass')),
            )
        elif _type == 'light':
            pool.apply_async(
                task_light,
                args=(snapNum, fid, proj, Path(f'inner_fc/snap{snapNum:03d}/light')),
            )

    pool.close()
    pool.join()
