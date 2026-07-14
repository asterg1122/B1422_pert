import numpy as np
import numba


# helper functions


@numba.njit(cache=True)
def sign(z):
    """Sign function.

    :param z: complex
    """
    x = z.real
    y = z.imag
    if x > 0 or (x == 0 and y >= 0):
        return 1
    else:
        return -1


def get_crit_muinv(muinv, X, Y):
    _mcr = np.bitwise_not(
        (np.sign(muinv[:-1, :-1]) == np.sign(muinv[1:, :-1]))
        & (np.sign(muinv[:-1, :-1]) == np.sign(muinv[:-1, 1:]))
    )
    # _mcr = muinv[1:, :-1] * muinv[:-1, 1:] < 0
    crx = (X[:-1, :-1] + X[:-1, 1:])[_mcr] / 2
    cry = (Y[:-1, :-1] + Y[1:, :-1])[_mcr] / 2
    return crx, cry


@numba.njit(cache=True)
def ellipse(x, y, phi, a, q, xc, yc):
    # NOTE: phi in radian
    b = a * q
    return ((x - xc) * np.cos(phi) + (y - yc) * np.sin(phi)) ** 2 / a**2 + (
        (x - xc) * np.sin(phi) - (y - yc) * np.cos(phi)
    ) ** 2 / b**2


@numba.njit(cache=True)
def cart2polar_jit(x, y, center_x=0, center_y=0):
    """Transforms cartesian coords [x,y] into polar coords [r,phi] in the frame of the
    lens center.

    :param x: set of x-coordinates
    :type x: array of size (n)
    :param y: set of x-coordinates
    :type y: array of size (n)
    :param center_x: rotation point
    :type center_x: float
    :param center_y: rotation point
    :type center_y: float
    :returns: array of same size with coords [r,phi]
    """
    coord_shift_x = x - center_x
    coord_shift_y = y - center_y
    r = np.sqrt(coord_shift_x**2 + coord_shift_y**2)
    phi = np.arctan2(coord_shift_y, coord_shift_x)
    return r, phi


@numba.njit(cache=True)
def e1e2_to_polar_jit(e1, e2):
    """Transforms complex ellipticity moduli in orientation angle and axis ratio.

    :param e1: eccentricity in x-direction
    :param e2: eccentricity in xy-direction
    :return: angle in radian, axis ratio (minor/major)
    """
    phi = np.arctan2(e2, e1) / 2
    c = np.sqrt(e1**2 + e2**2)
    c = np.minimum(c, 0.9999)
    q = (1 - c) / (1 + c)
    return phi, q


@numba.njit(cache=True)
def polar_to_e1e2_jit(phi, q):
    """Transforms orientation angle and axis ratio into complex ellipticity moduli e1,
    e2.

    :param phi: angle of orientation (in radian)
    :param q: axis ratio minor axis / major axis
    :return: eccentricities e1 and e2 in complex ellipticity moduli
    """
    e1 = (1.0 - q) / (1.0 + q) * np.cos(2 * phi)
    e2 = (1.0 - q) / (1.0 + q) * np.sin(2 * phi)
    return e1, e2


@numba.njit(cache=True)
def polar_to_g1g2_jit(phi, gamma):
    """

    :param phi: shear angle (radian)
    :param gamma: shear strength
    :return: shear components gamma1, gamma2
    """
    gamma1 = gamma * np.cos(2 * phi)
    gamma2 = gamma * np.sin(2 * phi)
    return gamma1, gamma2


@numba.njit(cache=True)
def g1g2_to_polar_jit(gamma1, gamma2):
    """
    :param gamma1: cartesian shear component
    :param gamma2: cartesian shear component
    :return: shear angle, shear strength
    """
    phi = np.arctan2(gamma2, gamma1) / 2
    gamma = np.sqrt(gamma1**2 + gamma2**2)
    return phi, gamma


@numba.njit(cache=True)
def rotate_jit(xcoords, ycoords, angle):
    """

    :param xcoords: x points
    :param ycoords: y points
    :param angle: angle in radians
    :return: x points and y points rotated ccw by angle theta
    """
    return xcoords * np.cos(angle) + ycoords * np.sin(angle), -xcoords * np.sin(
        angle
    ) + ycoords * np.cos(angle)
