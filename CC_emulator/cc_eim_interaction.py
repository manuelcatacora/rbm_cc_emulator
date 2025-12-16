import numpy as np
from typing import List, Tuple, Callable
import jax
import jax.numpy as jnp
from jax import jit, vmap
from jax import config
from functools import partial
import warnings

#config.update("jax_enable_x64", True)

def max_vol(basis, indxGuess):
    r'''basis looks like a long matrix, the columns are the "pillars" V_i(x):
        [   V_1(x)
            V_2(x)
            .
            .
            .
        ]
        indxGuess is a first guess of where we should "measure", or ask the questions

    '''
    nbases = basis.shape[1]
    interpBasis = np.copy(basis)

    for ij in range(len(indxGuess)):
        interpBasis[[ij,indxGuess[ij]],:] = interpBasis[[indxGuess[ij],ij],:]
    indexing = np.array(range(len(interpBasis)))

    for ij in range(len(indxGuess)):
        indexing[[ ij,indxGuess[ij] ]] = indexing[[ indxGuess[ij],ij ]]

    for iIn in range(1, 100):
        with np.errstate(divide='ignore', over='ignore', invalid='ignore'):
            B = np.dot(interpBasis, np.linalg.pinv(interpBasis[:nbases]))
            b = np.max(B)
            if b > 1:
            
                p1, p2 = np.where(B == b)[0][0], np.where(B == b)[1][0]
                interpBasis[[p1,p2],:] = interpBasis[[p2,p1],:]
                indexing[[p1,p2]] = indexing[[p2,p1]]
            else:
                break
        #this thing returns the indexes of where we should measure
    return np.sort(indexing[:nbases])

class Interaction_CC:
    '''
    defines a nuclear interaction, which needs to be affine
    '''
    def __init__(self, coordinate_space_potential_spherical: Callable[[float, jnp.array], float], #potential radial function V(r,alpha)
                 coordinate_space_potential_deformed: Callable[[float, jnp.array], float],
                 n_alpha_sph : int,                                                    # number of parameters in interaction potential
                 n_alpha_def : int):
        
        
        self.v_r_sph = coordinate_space_potential_spherical
        self.v_r_def = coordinate_space_potential_deformed
        self.n_alpha_sph = n_alpha_sph
        self.n_alpha_def = n_alpha_def
        
        
    def radial_potential_sph(self, 
                         r: float,            # radial value
                         *args: jnp.array      # parameter array
                         ):     
        '''
        takes as input the radial values and array of parameters and outputs the radial potential at the given "r" with alpha
        parameters.
        '''
        
        vr = self.v_r_sph(r, *args)
        
        return vr
    
    def radial_potential_def(self, 
                         r: float,            # radial value
                         *args:jnp.array      # parameter array
                            ):     
        '''
        takes as input the radial values and array of parameters and outputs the radial potential at the given "r" with alpha
        parameters.
        '''
        #-print(alpha,'a')
        vr_def = self.v_r_def(r, *args)
        
        return vr_def
    

class InteractionEIM_CC(Interaction_CC):
    def __init__(self, coordinate_space_potential_spherical: Callable[[float, jnp.array],float],    # radial potential function V(r,alpha)
                 coordinate_space_potential_deformed: Callable[[float, jnp.array],float],
                 n_alpha_sph: int,                                                          # number of parameters alpha in interaction
                 n_alpha_def: int,
                 training_array: np.array,# training array info
                 n_basis_sph: int = None,                                                  # number of basis in EIM
                 n_basis_def: int = None,
                 r_array : np.array = np.linspace(0.0, 40.0, 8001),
                 interaction_fn_factory : bool = True,
                 scaling_factor : float = None ):                                        # radial points at which matching is done for the EIM:

        #print(interaction_fn_factory, scaling_factor)

        if interaction_fn_factory and scaling_factor is not None:
            coordinate_space_potential_spherical = coordinate_space_potential_spherical(scaling_factor)
            coordinate_space_potential_deformed = coordinate_space_potential_deformed(scaling_factor)
        elif interaction_fn_factory and scaling_factor is None:
            warnings.warn("No scaling factor provided, using default scaling factor of 1.0")
            coordinate_space_potential_spherical = coordinate_space_potential_spherical(1.0)
            coordinate_space_potential_deformed = coordinate_space_potential_deformed(1.0)
        else:
            warnings.warn("Interaction function factory is not used, using provided functions directly")
        
        super().__init__(coordinate_space_potential_spherical, 
                         coordinate_space_potential_deformed,
                         n_alpha_sph, n_alpha_def)
            
        self.r_mesh = r_array
        self.training_parameters = training_array
        self.training_parameters_sph = training_array[:, 1:]

        snapshots_sph = np.array([self.radial_potential_sph(self.r_mesh, *theta) for theta in self.training_parameters_sph]).T
        snapshots_def = np.array([self.radial_potential_def(self.r_mesh, *theta) for theta in self.training_parameters]).T
        

        
        U_sph, S_sph, _ = np.linalg.svd(snapshots_sph, full_matrices=False)
        self.singular_values_sph = np.copy(S_sph)
        U_def, S_def, _ = np.linalg.svd(snapshots_def, full_matrices=False)
        self.singular_values_def = np.copy(S_def)
        
        if n_basis_sph is None:
            n_basis_sph = n_alpha_sph
        if n_basis_def is None:
            n_basis_def = n_alpha_def
                
        self.snapshots_sph = np.copy(U_sph[:, :n_basis_sph])
        self.snapshots_def = np.copy(U_def[:, :n_basis_def])
            
        # random r points between 0 and 2π fm
        i_max_sph = self.snapshots_sph.shape[0] // 2
        i_max_def = self.snapshots_def.shape[0] // 2
            
        di_sph = i_max_sph // (n_basis_sph - 1)
        di_def = i_max_def // (n_basis_def - 1)
            
        i_init_sph = np.arange(0, i_max_sph + 1, di_sph)
        i_init_def = np.arange(0, i_max_def + 1, di_def)
            
        self.match_indices_sph = max_vol(self.snapshots_sph, i_init_sph)
        self.match_indices_def = max_vol(self.snapshots_def, i_init_def)
                # np.random.randint(0, self.snapshots.shape[0], size=self.snapshots.shape[1]))
        
        
        self.match_points_sph = r_array[self.match_indices_sph]
        self.match_points_def = r_array[self.match_indices_def]
        self.r_i_sph = np.copy(self.match_points_sph)
        self.r_i_def = np.copy(self.match_points_def)
        self.Ainv_sph = np.linalg.inv(self.snapshots_sph[self.match_indices_sph])
        self.Ainv_def = np.linalg.inv(self.snapshots_def[self.match_indices_def])
        
        
        # Convert to JAX arrays
        self.r_i_sph = jnp.array(self.r_i_sph, dtype=jnp.complex64)
        self.r_i_def = jnp.array(self.r_i_def, dtype=jnp.complex64)
        self.Ainv_sph = jnp.array(self.Ainv_sph, dtype=jnp.complex64)
        self.Ainv_def = jnp.array(self.Ainv_def, dtype=jnp.complex64)
        self.snapshots_sph = jnp.array(self.snapshots_sph, dtype=jnp.complex64)
        self.snapshots_def = jnp.array(self.snapshots_def, dtype=jnp.complex64)
        
    def coefficients(self, alpha, alpha_sph):
        return InteractionEIM_CC.compute_coefficients(
            alpha,
            alpha_sph,
            self.r_i_sph,
            self.r_i_def,
            self.Ainv_sph,
            self.Ainv_def,
            self.v_r_sph,
            self.v_r_def
        )
    
    @staticmethod
    @partial(jit, static_argnames=["v_r_sph", "v_r_def"])
    def compute_coefficients(alpha, alpha_sph, r_i_sph, r_i_def, Ainv_sph, Ainv_def, v_r_sph, v_r_def):
        u_true_sph = v_r_sph(r_i_sph, *alpha_sph)
        u_true_def = v_r_def(r_i_def, *alpha)
        coeff_sph = Ainv_sph @ u_true_sph
        coeff_def = Ainv_def @ u_true_def
        return coeff_sph, coeff_def


    def radial_potential_emu(self,
        alpha: np.array, alpha_sph: np.array
    ):
        r'''Emulated interaction = $\hat{U}(s, \alpha, E)$

        Parameters:
            alpha (ndarray): interaction parameters
        
        Returns:
            u_hat (ndarray): emulated interaction

        '''
        a_sph, a_def = self.coefficients(alpha, alpha_sph)
        
        emu_sph = jnp.sum(a_sph * self.snapshots_sph, axis=1)
        emu_def = jnp.sum(a_def * self.snapshots_def, axis=1)
        
        return emu_sph, emu_def
    
    
    def basis_functions(self):
       r'''$u_j$ in $\tilde{U} \approx \hat{U} \equiv \sum_j \beta_j(\alpha) u_j$

       Parameters:
           s_mesh (ndarray): $s$ mesh points
       
       Returns:
           u_j (ndarray): "pillars" (MxN matrix; M = number of mesh points; N = number of pillars)

       '''
       return np.copy(self.snapshots_sph), np.copy(self.snapshots_def)
        







# class Interaction_CC:
#     '''
#     defines a nuclear interaction, which needs to be affine
#     '''
#     def __init__(self, coordinate_space_potential_spherical: Callable[[float, np.array], float], #potential radial function V(r,alpha)
#                  coordinate_space_potential_deformed: Callable[[float, np.array], float],
#                  n_alpha_sph : int,                                                    # number of parameters in interaction potential
#                  n_alpha_def : int):
        
        
#         self.v_r_sph = coordinate_space_potential_spherical
#         self.v_r_def = coordinate_space_potential_deformed
#         self.n_alpha_sph = n_alpha_sph
#         self.n_alpha_def = n_alpha_def
        
        
#     def radial_potential_sph(self, 
#                          r: float,            # radial value
#                          *args: np.array      # parameter array
#                          ):     
#         '''
#         takes as input the radial values and array of parameters and outputs the radial potential at the given "r" with alpha
#         parameters.
#         '''
        
#         vr = self.v_r_sph(r, *args)
        
#         return vr
    
#     def radial_potential_def(self, 
#                          r: float,            # radial value
#                          *args: np.array      # parameter array
#                             ):     
#         '''
#         takes as input the radial values and array of parameters and outputs the radial potential at the given "r" with alpha
#         parameters.
#         '''
#         #-print(alpha,'a')
#         vr_def = self.v_r_def(r, *args)
        
#         return vr_def
    
    # def basis_functions_sph(self, 
    #                     r_array: np.array     #radial array
    #                     ):
    #     '''
    #     takes in the radial array at which potential is to be calculated 
    #     and outputs an array for for which all the affine parameters are assumed to be 1 and the others zero
    #     '''
    #     return np.array([
    #         self.radial_potential_sph(r_array, *row) for row in np.eye(self.n_alpha_sph)
    #                      ]).T
   
    
    
    # def basis_functions_def(self, 
    #                     r_array: np.array,     #radial array
    #                     ):
    #     '''
    #     takes in the radial array at which potential is to be calculated 
    #     and outputs an array for which all the affine parameters are assumed to be 1
    #     '''
    #     return np.array([
    #         self.radial_potential_def(r_array, *row) for row in np.eye(self.n_alpha_def)
    #                      ]).T
            
    
    
    # def coefficients(self,
    #                  alpha: np.array  # interaction parameters
    #                  ):
    #     '''
    #     the coefficients that will be passed to the basis potential vector elements
    #     '''
        
    #     return alpha