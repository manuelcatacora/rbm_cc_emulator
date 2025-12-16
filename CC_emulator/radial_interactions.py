#import numpy as np
import jax.numpy as jnp
import jax.numpy as jnp
from jax import config
from jax import jit, vmap
from jax import Array

#config.update("jax_enable_x64", True)

MAX_ARG = jnp.log(1 / 1e-16)  # ~36.8


def woods_saxon_safe(r, R, a):
    """
    JAX-compatible Woods-Saxon shape:
    f(r) = 1 / (1 + exp((r - R)/a)) with safe overflow handling.
    """
    x = (r - R) / a
    x = jnp.asarray(x, dtype=jnp.complex64)

    # Apply masking logic without mutation
    safe_exp = jnp.where(jnp.real(x) <= MAX_ARG, 1.0 / (1.0 + jnp.exp(x)), 0.0)

    return safe_exp


def woods_saxon_prime_safe(r, R, a):
    """
    JAX-compatible derivative of the Woods-Saxon shape:
    f'(r) = -exp(x) / [a * (1 + exp(x))^2]
    """
    x = (r - R) / a
    x = jnp.asarray(x, dtype=jnp.complex64)

    expx = jnp.exp(x)
    num = -expx
    denom = a * (1.0 + expx) ** 2
    df = num / denom

    # Use where to safely mask overflow
    df_safe = jnp.where(jnp.real(x) <= MAX_ARG, df, 0.0)

    return df_safe



def woods_saxon_double_prime_safe(r, R, a):

    x = (r - R)/ a
    x = jnp.asarray(x, dtype=jnp.complex64)
    expx = jnp.exp(x)
    num = expx * (expx - 1)
    denom = a**2 * (1.0 + expx)**3
    d2f = num / denom

    # Use where to safely mask overflow
    d2f_safe = jnp.where(jnp.real(x) <= MAX_ARG, d2f, 0.0)

    return d2f_safe

@jit
def woods_saxon_potential(r, V0, R, a):
    """
    Full Woods-Saxon potential V(r) = -V0 * f(r)
    """
    return - V0 * woods_saxon_safe(r, R, a)

@jit
def woods_saxon_prime(r, V0, R, a):
    """
    Derivative V'(r) = V0 * f'(r)
    """
    return V0 * woods_saxon_prime_safe(r, R, a)

@jit
def woods_saxon_deformed_interaction(r, delta_lambda, V0, R, a):
    """
    First-order deformed Woods-Saxon interaction:
    V_def(r) = V0 * δλ / sqrt(4π) * f'(r)
    """
    prefactor = delta_lambda / jnp.sqrt(4 * jnp.pi)
    return V0 * prefactor * woods_saxon_prime_safe(r, R, a)


def woods_saxon_potential_factory(mass_13):
    """
    Returns a Woods-Saxon potential function with radius scaled by mass_13.
    That is, R_scaled = R * mass_13
    """
    @jit
    def scaled_potential(r, V0, R, a):
        R_scaled = R * mass_13
        return -V0 * woods_saxon_safe(r, R_scaled, a)
    
    return scaled_potential

def woods_saxon_deformed_interaction_factory(mass_13):
    """
    Returns a deformed Woods-Saxon interaction function with radius scaled by mass_13.
    That is, R_scaled = R * mass_13
    """
    @jit
    def scaled_deformed_interaction(r, delta_lambda, V0, R, a):
        R_scaled = R * mass_13
        prefactor = delta_lambda / jnp.sqrt(4 * jnp.pi)
        return V0 * prefactor * woods_saxon_prime_safe(r, R_scaled, a)
    
    return scaled_deformed_interaction




def total_woods_saxon_spherical_factory(mass_13):
    """
    Returns a total Woods-Saxon potential function with radius scaled by mass_13.
    That is, R_scaled = R * mass_13
    """
    @jit
    def total_spherical(r, V, R, a, W, R_w, a_w, W_s, R_s, a_s):

        return total_woods_saxon_spherical(r, V, R * mass_13, a, W, R_w * mass_13, a_w, W_s, R_s * mass_13, a_s)
    
    return total_spherical


def total_woods_saxon_deformed_factory(mass_13):
    """
    Returns a total deformed Woods-Saxon interaction function with radius scaled by mass_13.
    That is, R_scaled = R * mass_13
    """
    @jit
    def total_deformed(r, delta_lambda, V, R, a, W, R_w, a_w, W_s, R_s, a_s):

        return total_woods_saxon_deformed(r, delta_lambda, V, R * mass_13, a, W, R_w * mass_13, a_w, W_s, R_s * mass_13, a_s)
    
    return total_deformed






@jit
def total_woods_saxon_spherical(r : Array, 
                                     V : float, 
                                     R : float, 
                                     a : float,
                                     W : float,
                                     R_w : float,
                                     a_w : float,
                                     W_s, 
                                     R_s,
                                     a_s):

    total = woods_saxon_potential(r, V, R, a) - 1j * woods_saxon_potential(r, W, R_w, a_w) - 1j * 4 * a_s * woods_saxon_prime(r, W_s, R_s, a_s)

    return total


@jit
def total_woods_saxon_deformed(r : Array,
                               delta_lambda : float,
                               V : float, 
                               R : float, 
                               a : float,
                               W : float,
                               R_w : float,
                               a_w : float,
                               W_s, 
                               R_s,
                               a_s):
    
    prefactor = delta_lambda / jnp.sqrt(4 * jnp.pi)

    total = prefactor * (woods_saxon_prime(r, V, R, a) - 1j * woods_saxon_prime(r, W, R_w, a_w) + 1j * 4 * a_s * W_s * woods_saxon_double_prime_safe(r, R_s, a_s))

    return total



# def woods_saxon_prime_safe(r, R, a):
#     """
#     Derivative f'(r) = -exp(x) / [a * (1 + exp(x))^2]
#     """
#     x = (r - R) / a
#     x = jnp.asarray(x, dtype=jnp.complex128)

#     dV = np.zeros_like(x, dtype=np.complex128)
#     mask = np.real(x) <= MAX_ARG
#     ex = np.exp(x[mask])
#     dV[mask] = -ex / (a * (1 + ex) ** 2)

#     return dV


# def woods_saxon_safe(r, R, a):
#     """
#     Woods-Saxon shape f(r) = 1 / (1 + exp((r - R)/a))
#     Safe for np.complex128 input
#     """
#     x = (r - R) / a
#     x = jnp.asarray(x, dtype=jnp.complex128)

#     V = jnp.zeros_like(x, dtype=jnp.complex128)
#     mask = jnp.real(x) <= MAX_ARG  # safe cutoff based on real part
#     V[mask] = 1.0 / (1.0 + jnp.exp(x[mask]))

#     return V