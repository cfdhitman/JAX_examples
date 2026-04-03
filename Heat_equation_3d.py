"""
3D Heat Equation Solver using Strang Splitting and JAX.
Author: Austin (Xueyu) Ji
"""

import jax
import os
import jax.numpy as jnp
import matplotlib.pyplot as plt
import pyvista as pv
import numpy as np
import time

# Enable 64-bit precision for scientific computing
jax.config.update("jax_enable_x64", True)

#  Constants 
N_POINTS = 101
KAPPA1 = 0.001
DT =  0.1
N_STEPS = 10
T_BOUNDARY = 0.0


# We transpose the target axis to the last position to leverage JAX vmap efficiency
configure_permutation = {
    "x": (1, 2, 0),
    "y": (0, 2, 1),
    "z": (0, 1, 2)
}

configure_inverse_permutation = {
    "x": (2, 0, 1),
    "y": (0, 2, 1),
    "z": (0, 1, 2)
}


def initial_grid():
    #Cartesian mesh
    x = jnp.linspace(0, 1, N_POINTS)
    y = jnp.linspace(0, 1, N_POINTS)
    z = jnp.linspace(0, 1, N_POINTS)

    X, Y, Z = jnp.meshgrid(x, y, z, indexing='ij')

    delta = x[1] - x[0]
    
    return x, y, z, X, Y, Z, delta

def initial_condition(X, Y, Z):
    # define a hot cube

    mask = (X < 0.75) & (X > 0.25) & (Y < 0.75) & (Y > 0.25) & (Z < 0.75) & (Z > 0.25)

    return jnp.where(mask, 1.0, 0.0)



def get_tridiagonal_coeffs(dt,delta, kappa):
    """
    Computes the coefficients for the Jax Tridiagonal solver
    Returns: (Upper, Diagonal, Lower) vectors.
    """

    inverse_delta_squared = 1.0 / delta**2
    coef = kappa * dt * inverse_delta_squared

    A_upper = -1.0 * coef * jnp.ones(N_POINTS - 2)
    A_diag =  1.0 + 2.0 * coef* jnp.ones(N_POINTS - 2)
    A_lower = -1.0 * coef * jnp.ones(N_POINTS - 2)

    A_upper = A_upper.at[-1].set(0.0)
    A_lower = A_lower.at[0].set(0.0)

    return A_upper, A_diag, A_lower

def tridiagonal_solver(A_upper, A_diag, A_lower, b):
    
    b_2d = b.reshape(-1,1)
    out = jax.lax.linalg.tridiagonal_solve(A_lower, A_diag, A_upper, b_2d)
    
    return out.reshape(-1)


def exponential_operator_pade(T, axis_name, upper, diag, lower):
    """
    Applies the 1D implicit operator along a specified spatial axis.
    """

    # Transpose the target axis to the last dimension
    T_tr = jnp.transpose(T, configure_permutation[axis_name])

    # Extract internal nodes and solve
    T_core = T_tr[1:-1, 1:-1, 1:-1]

    T_out = vmap_tri_xyz(
        upper, 
        diag, 
        lower, 
        T_core)

    # Update field and revert transposition
    T_tr = T_tr.at[1:-1, 1:-1, 1:-1].set(T_out)

    return jnp.transpose(T_tr, configure_inverse_permutation[axis_name])


def save_vtk(T, x, y, z, filename="result.vtk"):
    T_np = np.array(T) 
   
    grid = pv.RectilinearGrid(np.array(x), np.array(y), np.array(z))
    
    grid.point_data["Temperature"] = T_np.flatten(order="F")

    grid.save(filename)



"""

Intialization

"""


#Initialize the computational grid
x,y,z,X,Y,Z, delta = initial_grid()

#Intialize the scalar field
T = initial_condition(X, Y, Z)

#check initial condition
T_o = T

#Assemble the banded diagonal terms for half and full step time advancing
A_upper_half, A_diag_half, A_lower_half = get_tridiagonal_coeffs(0.5 * DT, delta, KAPPA1)

A_upper_full, A_diag_full, A_lower_full = get_tridiagonal_coeffs(DT, delta, KAPPA1)


vmap_tri_y = jax.vmap(tridiagonal_solver, in_axes=(None, None, None,0))
vmap_tri_xyz = jax.vmap(vmap_tri_y, in_axes=(None, None, None,0))


def time_step(T, _):
    """
    Strang Splitting: 
    
    y^{n+1} = exp(A dt/2) * exp(B dt/2) * exp(C dt) * exp(B dt/2) * exp(A dt/2) y^{n}

    
    """
    
    T = exponential_operator_pade(T, "x", A_upper_half, A_diag_half, A_lower_half)

    T = exponential_operator_pade(T, "y", A_upper_half, A_diag_half, A_lower_half)

    T_z = vmap_tri_xyz(A_upper_full, A_diag_full, A_lower_full, T[1:-1, 1:-1, 1:-1])
    T = T.at[1:-1, 1:-1, 1:-1].set(T_z)

    T = exponential_operator_pade(T, "y", A_upper_half, A_diag_half, A_lower_half)
    
    T = exponential_operator_pade(T, "x", A_upper_half, A_diag_half, A_lower_half)

    return T, _


jax_time_step = jax.jit(time_step)

# Warm-up 
_ = jax_time_step(T, None)


start_calc = time.perf_counter()

T_final,_ = jax.lax.scan(jax_time_step, T, length = N_STEPS)

T_final.block_until_ready()

end_calc = time.perf_counter()

print(f"Running time {end_calc - start_calc:.4f} s")

"""
Export to the working folder
"""

T_final_cpu = jax.device_get(T_final)

filename = "heat_equation_3d.vtk"

path = os.path.join(os.getcwd(), filename)

save_vtk(T_final_cpu, x, y, z, filename=path)