from cc_basis_frescox import CC_basis_frescox
import jax
import jax.numpy as jnp
from jax import jit, vmap
from jax import config
from functools import partial
import warnings
from cc_eim_interaction import InteractionEIM_CC
from typing import Callable
import numpy as np

#config.update("jax_enable_x64", True)

class CC_emulator_frescox_jax(CC_basis_frescox):
    """
    JAX version of the CC_basis_frescox class.
    This class is used to compute the basis functions for the coupled cluster method.
    It inherits from the CC_basis_frescox class and overrides some methods to use JAX for automatic differentiation and vectorization.
    """

    def __init__(self, 
                 mass_t : float, 
                 charge_t : float, 
                 mass_p : float, 
                 charge_p :  float, 
                 E_lab : float, 
                 E_states : list, 
                 I_states : list, 
                 J_tot_max : int, 
                 reaction_name : str, 
                 training_array : jnp.ndarray, 
                 EIM_training_array : jnp.ndarray, 
                 nbasis : int,
                 n_alpha_sph : int,
                 n_alpha_def : int,
                 coordinate_space_potential_spherical: Callable[[float, jnp.array],float],
                 coordinate_space_potential_deformed: Callable[[float, jnp.array],float],
                 load_from_file: bool = False,                                          # if True, load the training solutions from file
                 n_basis_sph: int = None,                                                  # number of basis in EIM
                 n_basis_def: int = None,
                 r_grid : np.array = np.linspace(0.0, 40.0, 8001),
                 interaction_fn_factory : bool = True
                 ):
        
        super().__init__(mass_t , charge_t, mass_p, charge_p, E_lab, E_states, I_states, J_tot_max, reaction_name, training_array,  nbasis)

        # get the solutions, the first, second derivative and the singular values from the training array
        #_ = self.train_and_process_solutions()

        # get the dicionaries with the basis function. after appying the key -> J, nch_cols, nch_rows, nbasis, rgrid
        self.cc_basis_dic, self.cc_d1_basis_dic, self.cc_d2_basis_dic, self.sing_vals_dic = self.extract_basis_set(nbasis, load_from_file=load_from_file)
        
        
        # basis elements for the empirical interpolation method (EIM)
        # class shape: (n_eim_basis, rgrid)
        if interaction_fn_factory:
            self.class_EIM = InteractionEIM_CC(coordinate_space_potential_spherical, coordinate_space_potential_deformed, n_alpha_sph, n_alpha_def, EIM_training_array, n_basis_sph, n_basis_def, interaction_fn_factory=interaction_fn_factory, scaling_factor=mass_t**(1/3))
            self.eim_sph_basis, self.eim_def_basis = np.array(self.class_EIM.snapshots_sph, dtype=np.complex128).T, np.array(self.class_EIM.snapshots_def, dtype=np.complex128).T
        
        else:
            self.class_EIM = InteractionEIM_CC(coordinate_space_potential_spherical, coordinate_space_potential_deformed, n_alpha_sph, n_alpha_def, EIM_training_array, n_basis_sph, n_basis_def)
            self.eim_sph_basis, self.eim_def_basis = np.array(self.class_EIM.snapshots_sph, dtype=np.complex128).T, np.array(self.class_EIM.snapshots_def, dtype=np.complex128).T
        
        #print(self.eim_sph_basis.shape, self.eim_def_basis.shape)

        #generate the batched geometric couplings. After the key is accessed:
        # per key: (J, nch_rows, nch_cols)
        self.matrix_couplings_batched, _ = self.couplings.generate_couplings_batched(2.0)
        

        # multiply the geometri couplings with the coupling EIM basis functions
        # mutiplication per key: (J, nch_rows, nch_cols, 1, 1) * (1, 1, 1, nbasis_eim, r_grid)
        for key in self.keys:
            homogenerous_matrices = self.matrix_couplings_batched[key]
            homogenerous_matrices = homogenerous_matrices[:, :, :, np.newaxis, np.newaxis] * self.eim_def_basis[np.newaxis, np.newaxis, np.newaxis, :, :] # shape(J, nch, nch, n_basis_eim, r_grid)
            self.matrix_couplings_batched[key] = homogenerous_matrices
            #print(homogenerous_matrices.shape)
        
        self.r_grid = r_grid
        self.load_from_file = load_from_file

        self.n_basis_sph = n_basis_sph
        self.n_basis_def = n_basis_def

        self.n_alpha_sph = n_alpha_sph
        self.n_alpha_def = n_alpha_def
        self.lhs_eim_couplings_dict, self.lhs_eim_diag_dict, self.lhs_fixed_dict, self.rhs_eim_couplings_dict, self.rhs_eim_diag_dict, self.rhs_fixed_dict, self.basis_reshape_dic, self.free_sol_dic = self.precompute_all_integrals()
        self.precompiled_wf_solver_functions = {}
        _, self.param_shape = EIM_training_array.shape
        self.precompile_wf_solvers()

    def precompute_all_integrals(self):
        eim_diag = self.eim_sph_basis
        hbar_2mu = self.hbar_2mu
        lhs_eim_couplings_dict, lhs_eim_diag_dict, lhs_fixed_dict = {}, {}, {}
        rhs_eim_couplings_dict, rhs_eim_diag_dict, rhs_fixed_dict = {}, {}, {}
        basis_reshape_dic = {}
        free_sol_dic = {}

        for key in self.keys:
            E_array_j = self.E_batched[key]
            l_array = self.l_batched[key]
            I_array = self.I_batched[key]
            factor_r_2 = 1.0 / ((self.r_grid+ 1e-7) ** 2)
            centrifugal_arr = np.array([[l*(l+1)*factor_r_2 for l in l_j]for l_j in l_array]) # shape (J, nch, rgrid)
            
            free_sol = np.array([[self.free_dic.get((l, I), None) for l, I in zip(lv, Iv)]for lv, Iv in zip(l_array, I_array)]) # shape (J, nch_rows, rgrid)
            free_sol_d2 = np.array([[self.free_der2_dic.get((l, I), None) for l, I in zip(lv, Iv)]for lv, Iv in zip(l_array, I_array)]) # shape (J, nch_rows, rgrid)

            free_sol_arr = np.zeros((free_sol.shape[0], key, free_sol.shape[1], free_sol.shape[2]), dtype=np.complex128) # shape (J, nch_rows, nch_cols, rgrid)
            for i in range(key):
                free_sol_arr[:,i, i, :] = free_sol[:,i, :]
            
            eim_couplings_homogeneous_j = self.matrix_couplings_batched[key]
            basis_functions_homogeneous = self.cc_basis_dic[key]

            d2_basis_functions_homogeneous = self.cc_d2_basis_dic[key]

            J, nch_cols, nch_rows, nbasis, rgrid = basis_functions_homogeneous.shape

            # fill_matrix = np.zeros((nch_rows * nbasis, nch_rows * nbasis), dtype=np.complex128)
            # fill_matrix_eim = np.zeros((nch_rows * nbasis, nch_rows * nbasis, self.n_alpha_sph), dtype=np.complex128)
            # v_fill = np.zeros((nch_rows * nbasis), dtype=np.complex128)
            # v_fill_eim = np.zeros((nch_rows * nbasis, self.n_alpha_sph), dtype=np.complex128)



            J_lhs_eim_couplings, J_lhs_eim_diag, J_lhs_fixed, J_rhs_eim_couplings, J_rhs_eim_diag,  J_rhs_fixed = [], [], [], [], [], []


            for j in range(J):
                E_array = E_array_j[j, :]  # shape: (nch_rows, )
                lhs_eim_couplings, lhs_eim_diag, lhs_fixed, rhs_eim_couplings, rhs_eim_diag, rhs_fixed = [], [], [], [], [], []
                free_sol_ext = free_sol[j, :, :]  # shape: (nch_rows, rgrid)
                free_sol_d2_ext = free_sol_d2[j, :, :]  # shape: (nch_rows, rgrid)
                eim_couplings_homogeneous = eim_couplings_homogeneous_j[j, :, :, :]  # shape: (nch_rows, nch_cols, rgrid, eim_basis)
                for incoming_idx in range(nch_cols):

                    fill_matrix_centri = np.zeros((nch_rows * nbasis, nch_rows * nbasis), dtype=np.complex128)
                    fill_matrix_d2 = np.zeros((nch_rows * nbasis, nch_rows * nbasis), dtype=np.complex128)
                    fill_matrix_energy = np.zeros((nch_rows * nbasis, nch_rows * nbasis), dtype=np.complex128)
                    fill_matrix_eim_couplings = np.zeros((nch_rows * nbasis, nch_rows * nbasis, self.n_alpha_sph), dtype=np.complex128)
                    fill_matrix_eim_diag = np.zeros((nch_rows * nbasis, nch_rows * nbasis, self.n_alpha_sph), dtype=np.complex128)
                    v_fill = np.zeros((nch_rows * nbasis), dtype=np.complex128)
                    v_fill_eim_couplings = np.zeros((nch_rows * nbasis, self.n_alpha_sph), dtype=np.complex128)
                    v_fill_eim_diag = np.zeros((nch_rows * nbasis, self.n_alpha_sph), dtype=np.complex128)

                    cols = basis_functions_homogeneous[j, incoming_idx, :, :, :]  # shape: (nch_rows, basis, rgrid)
                    d2_cols = d2_basis_functions_homogeneous[j, incoming_idx, :, :, :]  # shape: (nch_rows, basis, rgrid)
                    centri_per_j = centrifugal_arr[j, :, :]  # shape: (nch_rows, rgrid)

                    eim_couplings_integral = CC_emulator_frescox_jax.eim_couplings_integral(fill_matrix_eim_couplings, eim_couplings_homogeneous, cols, nch_rows, nbasis)
                    eim_diag_integral = CC_emulator_frescox_jax.eim_diag_integral(fill_matrix_eim_diag, eim_diag, cols, nch_rows, nbasis)
                    #if key == 2:
                        #print("eim_diag_integral:", fill_matrix_eim_diag)
                    fixed_integral = CC_emulator_frescox_jax.centrifugal_integral(fill_matrix_centri, centri_per_j, cols, nch_rows, nbasis, hbar_2mu)
                    fixed_integral += CC_emulator_frescox_jax.d2_integral(fill_matrix_d2, cols, d2_cols, nch_rows, nbasis, hbar_2mu)
                    fixed_integral += CC_emulator_frescox_jax.energy_integrals(fill_matrix_energy, E_array, cols, nch_rows, nbasis)

                    fixed_rhs = CC_emulator_frescox_jax.remnant_energy_integral(v_fill, incoming_idx, E_array, centri_per_j, cols, free_sol_ext, free_sol_d2_ext, nbasis, hbar_2mu)
                    eim_diag_rhs = CC_emulator_frescox_jax.remnant_eim_diag_integral(v_fill_eim_diag, incoming_idx, eim_diag, cols, free_sol_ext, nbasis)
                    eim_couplings_rhs = CC_emulator_frescox_jax.remnant_coupling_integral(v_fill_eim_couplings, incoming_idx, eim_couplings_homogeneous, cols, free_sol_ext, nch_rows, nbasis)

                    lhs_eim_couplings.append(eim_couplings_integral)
                    lhs_eim_diag.append(eim_diag_integral)
                    lhs_fixed.append(fixed_integral)
                    rhs_eim_couplings.append(eim_couplings_rhs)
                    rhs_eim_diag.append(eim_diag_rhs)
                    rhs_fixed.append(fixed_rhs)

                J_lhs_eim_couplings.append(lhs_eim_couplings)
                J_lhs_eim_diag.append(lhs_eim_diag)
                J_lhs_fixed.append(lhs_fixed)
                J_rhs_eim_couplings.append(rhs_eim_couplings)
                J_rhs_eim_diag.append(rhs_eim_diag)
                J_rhs_fixed.append(rhs_fixed)

            lhs_eim_couplings_dict[key] = jnp.array(J_lhs_eim_couplings, dtype=jnp.complex64).reshape(J * nch_cols, nch_rows * nbasis, nch_rows * nbasis, self.n_alpha_def)
            lhs_eim_diag_dict[key] = jnp.array(J_lhs_eim_diag, dtype=jnp.complex64).reshape(J * nch_cols, nch_rows * nbasis, nch_rows * nbasis, self.n_alpha_sph)
            lhs_fixed_dict[key] = jnp.array(J_lhs_fixed, dtype=jnp.complex64).reshape(J * nch_cols, nch_rows * nbasis, nch_rows * nbasis)
            rhs_eim_couplings_dict[key] = jnp.array(J_rhs_eim_couplings, dtype=jnp.complex64).reshape(J * nch_cols, nch_rows * nbasis, self.n_alpha_def)
            rhs_eim_diag_dict[key] = jnp.array(J_rhs_eim_diag, dtype=jnp.complex64).reshape(J * nch_cols, nch_rows * nbasis, self.n_alpha_sph)
            rhs_fixed_dict[key] = jnp.array(J_rhs_fixed, dtype=jnp.complex64).reshape(J * nch_cols, nch_rows * nbasis)
            basis_reshape_dic[key] = jnp.array(basis_functions_homogeneous, dtype=jnp.complex64).reshape(J * nch_cols, nch_rows, nbasis, rgrid)
            free_sol_dic[key] = jnp.array(free_sol_arr, dtype=jnp.complex64).reshape(J * nch_rows, nch_cols, rgrid)


        return lhs_eim_couplings_dict, lhs_eim_diag_dict, lhs_fixed_dict, rhs_eim_couplings_dict, rhs_eim_diag_dict, rhs_fixed_dict, basis_reshape_dic, free_sol_dic

    def precompile_wf_solvers(self):
        """
        Precompiles the solver functions for each shape in the shapes_dict.
        This is done to speed up the computation of the wavefunctions.
        """
        n_params = self.param_shape
        for key in self.keys:
            shapes = self.shapes_dict[key]
            coeff_fn = self.class_EIM.coefficients
            basis_reshape = self.basis_reshape_dic[key]
            free_sol = self.free_sol_dic[key]
            lhs_fixed = self.lhs_fixed_dict[key]
            lhs_eim_diag = self.lhs_eim_diag_dict[key]
            lhs_eim_couplings = self.lhs_eim_couplings_dict[key]
            rhs_fixed = self.rhs_fixed_dict[key]
            rhs_eim_diag = self.rhs_eim_diag_dict[key]
            rhs_eim_couplings = self.rhs_eim_couplings_dict[key]
            nbasis = self.nbasis
            random_params = jax.random.normal(jax.random.PRNGKey(0), shape=(n_params,))  # Random parameters for the coefficients function
            

            solver_fn = CC_emulator_frescox_jax.make_wf_solver_per_shape(coeff_fn, 
                                                                    shapes, 
                                                                    basis_reshape, 
                                                                    free_sol, 
                                                                    lhs_fixed, 
                                                                    lhs_eim_diag, 
                                                                    lhs_eim_couplings, 
                                                                    rhs_fixed, 
                                                                    rhs_eim_diag, 
                                                                    rhs_eim_couplings,
                                                                    nbasis)
            
            _ = solver_fn(random_params, random_params[1:])
            
            self.precompiled_wf_solver_functions[key] = solver_fn


    def solve_jit(self, alpha, alpha_sph):
        return {
            key: self.precompiled_wf_solver_functions[key](alpha, alpha_sph)
            for key in self.keys
        }
        
    @staticmethod
    def make_wf_solver_per_shape(coeff_fn, 
                          shapes, 
                          basis_reshape, 
                          free_sol, 
                          lhs_fixed, 
                          lhs_eim_diag, 
                          lhs_eim_couplings, 
                          rhs_fixed, 
                          rhs_eim_diag, 
                          rhs_eim_couplings, 
                            nbasis):
        """
        Creates a jitted solver function specific to a given shape and static data.
        Only alpha, alpha_sph are dynamic inputs.
        """

        J, _, nch, r_len = shapes 

        @jit  # or jit(static_argnums=...) if shapes were passed
        def solver(alpha, alpha_sph):
            coeff_sph, coeff_def = coeff_fn(alpha, alpha_sph)

            lhs = lhs_fixed + \
                jnp.einsum('ijkl, l -> ijk', lhs_eim_diag, coeff_sph) + \
                jnp.einsum('ijkl, l -> ijk', lhs_eim_couplings, coeff_def)

            rhs = rhs_fixed + \
                jnp.einsum('ijl, l -> ij', rhs_eim_diag, coeff_sph) + \
                jnp.einsum('ijl, l -> ij', rhs_eim_couplings, coeff_def)

            coeff_batch = jnp.linalg.solve(lhs, -rhs[..., None]).squeeze(-1)
            coeff_batch = coeff_batch.reshape(J * nch, nch, nbasis)

            solution = jnp.einsum('ijkl, ijk -> ijl', basis_reshape, coeff_batch)
            solution += free_sol
            solution = solution.reshape(J, nch, nch, r_len)
            return jnp.transpose(solution, (0, 2, 1, 3))

        return solver




    @staticmethod
    def eim_couplings_integral(fill_matrix_eim, matrix_eim_def, cols, nch_rows, basis):
        '''
        integrate over the radial coordinates the interaction martrix elements that generate
        the couplings
        @params:
        - fill_matrix_eim: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis, eim_basis)
        - matrix_eim_def: interaction matrix of shape (nch_rows, nch_cols, eim_basis, rgrid)
        - cols: columns of the basis set of shape (nch_rows, basis, rgrid)
        - nch_rows: number of channels
        - basis: number of basis functions

        '''
        for c_idx in range(nch_rows):
            basis_cols = cols[c_idx, :, :]                                                  #shape: (basis, rgrid) :: 
            for r_idx in range(nch_rows):
                basis_rows = cols[r_idx, :, :]                                              #shape: (basis, rgrid) :: 
                eim = matrix_eim_def[r_idx, c_idx, :, :]                                    #shape: (eim_basis, rgrid) 
                rhs = basis_cols[:, np.newaxis, :] * eim[np.newaxis, :, :]                  #shape: (basis, eim_basis, rgrid)  
                integral = np.einsum('ij,klj->ikl', basis_rows, rhs)                        #shape: (basis, basis, eim_basis)
                fill_matrix_eim[r_idx * basis : (r_idx +1) * basis, c_idx * basis : (c_idx + 1) * basis, :] = integral  

        return fill_matrix_eim
    
    @staticmethod
    def eim_diag_integral(fill_matrix_eim, eim_sph, cols, nch_rows, basis):
        '''
        integrate over the radial coordinates the diagonal interaction martrix elements
        @params:
        - fill_matrix_eim: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis, eim_basis)
        - eim_sph: eim interpolation matrix of shape (eim_basis, rgrid)
        - cols: columns of the basis set of shape (nch_rows, basis, rgrid
        - nch_rows: number of channels
        - basis: number of basis functions
        '''

        for r_idx in range(nch_rows):
            basis_rows = cols[r_idx, :, :]                                  #shape: (basis, rgrid)
            eim = eim_sph[:, :]                                             #shape: (eim_basis, rgrid)
            rhs = basis_rows[:, np.newaxis, :] * eim[np.newaxis, :, :]      #shape: (basis, eim_basis, rgrid)
            integral = np.einsum('ij,klj->ikl', basis_rows, rhs)            #shape: (basis, basis, eim_basis)
            fill_matrix_eim[r_idx * basis : ( r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis, :] = integral
            #print("integral shape:", integral.shape, 'row index:', r_idx)
            #print("fill_matrix_eim:", fill_matrix_eim[:,:,0])
            ########## this is correct shaping ##########

        return fill_matrix_eim

    @staticmethod
    def centrifugal_integral(fill_matrix, centri_arr, cols, nch_rows, basis, hbar_2mu):
        '''
        @params:
        - fill_matrix: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis)
        - centri_arr: centrifugal potential array of shape (nch_rows, rgrid)
        - cols: columns of the basis set of shape (nch_rows, basis, rgrid
        - nch_rows: number of channels
        - basis: number of basis functions
        - hbar_2mu: constant hbar/(2*mu) where mu is the reduced mass of the system
        '''
        for r_idx in range(nch_rows):
            basis_rows = cols[r_idx, :, :]                               #shape: (basis, rgrid)
            centri = hbar_2mu * centri_arr[r_idx,:]                      #shape: (rgrid)
            rhs = basis_rows * centri[np.newaxis, :]                     #shape: (basis, rgrid)
            integral = np.einsum('ij,kj->ik',basis_rows, rhs )           #shape: (basis, basis)
            fill_matrix[r_idx * basis : (r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis] = integral

        return fill_matrix
    
    @staticmethod
    def d2_integral(fill_matrix, cols, d2_cols, nch_rows, basis, hbar_2mu):
        '''
        @params:
        - fill_matrix: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis)
        - cols: columns of the basis set of shape (nch_rows, basis, rgrid
        - d2_cols: second derivative of the columns of the basis set of shape (nch_rows, basis, rgrid)
        - nch_rows: number of channels
        - basis: number of basis functions
        - hbar_2mu: constant hbar/(2*mu) where mu is the reduced mass of the system
        '''
        for r_idx in range(nch_rows):
            basis_rows = cols[r_idx, :, :]                                #shape: (basis, rgrid)
            rhs = - hbar_2mu * d2_cols[r_idx, :, :]                        #shape: (basis, rgrid)
            integral = np.einsum('ij,kj->ik', basis_rows, rhs)            #shape: (basis, basis)
            fill_matrix[r_idx * basis : (r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis] = integral

        return fill_matrix
    
    @staticmethod
    def energy_integrals(fill_matrix, Energy, cols, nch_rows, basis):
        '''
        @params:
        - fill_matrix: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis)
        - Energy: energy of the incoming channel of shape (nch_rows, )
        - cols: columns of the basis set of shape (nch_rows, basis, rgrid
        - nch_rows: number of channels
        - basis: number of basis functions
        '''

        for r_idx in range(nch_rows):
            basis_rows = cols[r_idx, :, :]                                 #shape: (basis, rgrid)
            rhs = -Energy[r_idx] * basis_rows                              #shape: (basis, rgrid)
            integral = np.einsum('ij,kj->ik', basis_rows, rhs)             #shape: (basis, basis)
            fill_matrix[r_idx * basis : (r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis ] = integral

        return fill_matrix

    @staticmethod
    def remnant_energy_integral(v_fill, incoming_idx, Energy, centri_arr,  cols, free_sol, d2_free_sol, basis, hbar_2mu):
        '''
        @params:
        v_fill: vector to fill with the integral values with shape (nch_rows * basis, )
        incoming_idx: index of the incoming channel
        Energy: energy of the incoming channel of shape (nch_rows, )
        centri_arr: centrifugal potential array of shape (nch_rows, rgrid)
        cols: columns of the basis set of shape (nch_rows, basis, rgrid)
        free_sol: free solution of shape (nch_rows, rgrid)
        d2_free_sol: second derivative of the free solution of shape (nch_rows, rgrid)
        basis: number of basis functions
        hbar_2mu: constant hbar/(2*mu) where mu is the reduced mass of the system
        '''
        basis_rows = cols[incoming_idx, :, :]                               #shape: (basis, rgrid)
        rhs = -Energy[incoming_idx] * free_sol[incoming_idx, :] - hbar_2mu * d2_free_sol[incoming_idx, :] + hbar_2mu * centri_arr[incoming_idx, :] * free_sol[incoming_idx, :] #shape:(rgrid)
        integral = np.einsum('ij,j->i', basis_rows, rhs )
        v_fill[incoming_idx * basis : (incoming_idx + 1) * basis] = integral
        return v_fill

    @staticmethod
    def remnant_eim_diag_integral(v_fill_eim, incoming_idx, eim_sph, cols, free_sol, basis):
        '''
        @params:
        free_v_fill: vector to fill with the integral values with shape (nch_rows * basis, eim_basis)
        incoming_idx: index of the incoming channel
        eim_sph: eim interpolation matrix of shape (eim_basis, rgrid)
        cols: columns of the basis set of shape (nch_rows, basis, rgrid)
        free_sol: free solution of shape (nch_rows, rgrid)
        '''
        basis_rows = cols[incoming_idx, :, :]                                           #shape: (basis, rgrid)
        rhs = free_sol[incoming_idx, np.newaxis, :] * eim_sph[ :, :]                    #shape: (eim_basis, rgrid)
        integral = np.einsum('ij,kj->ik', basis_rows, rhs)                              # shape: (basis, eim_basis)
        v_fill_eim[incoming_idx * basis : (incoming_idx + 1) * basis, :] = integral     #shape: (nch_rows * basis, eim_basis)

        return v_fill_eim

    @staticmethod
    def remnant_coupling_integral(v_fill_eim, incoming_idx, matrix_eim_def, cols, free_sol, nch_rows, basis):
        '''
        @params: 
        incoming_idx: index of the incoming channel
        matrix_eim_def: interaction matrix of shape (nch_rows, nch_cols, eim_basis, rgrid)
        cols: columns of the basis set of shape (nch_rows, basis, rgrid)
        free_sol: free solution of shape (nch_rows, rgrid)
        nch_rows: number of channels
        basis: number of basis functions
        '''
        for r_idx in range(nch_rows):
            basis_rows = cols[r_idx, :, :]                                          #shape: (basis, rgrid)
            eim = matrix_eim_def[r_idx, incoming_idx, :, :]                         #shape: (eim_basis, rgrid)
            rhs = free_sol[incoming_idx, np.newaxis, :] * eim                       #shape: (eim_basis, rgrid)
            integral = np.einsum('ij, kj -> ik', basis_rows, rhs)                   #shape: (basis, eim_basis)
            v_fill_eim[r_idx * basis : (r_idx + 1) * basis, :] = integral           #shape: (nch * basis, eim_basis)

        return v_fill_eim


        







    # #J * nch_cols, nch_rows, nbasis, rgrid basis
    # def solve_wavefunctions(self, alpha, alpha_sph):

    #     coeff_sph, coeff_def = self.class_EIM.coefficients(alpha, alpha_sph)

    #     solutions_dict = {}

    #     for key in self.keys:
    #         J, _, nch, r_len = self.shapes_dict[key] 
    #         basis = self.basis_reshape_dic[key] # shape: (J * nch_cols, nch_rows, nbasis, rgrid)
    #         free_sol = self.free_sol_dic[key] # shape: (J * nch_rows, nch_cols, rgrid)
    #         lhs_fixed = self.lhs_fixed_dict[key] + jnp.einsum('ijkl, l->ijk', self.lhs_eim_diag_dict[key], coeff_sph) + jnp.einsum('ijkl, l->ijk', self.lhs_eim_couplings_dict[key], coeff_def)
    #         rhs_fixed = self.rhs_fixed_dict[key] + jnp.einsum('ijl, l -> ij', self.rhs_eim_diag_dict[key], coeff_sph) + jnp.einsum('ijl, l -> ij', self.rhs_eim_couplings_dict[key], coeff_def) 
    #         coeff_batch = jnp.linalg.solve(lhs_fixed, -1 * rhs_fixed[..., None]).squeeze(-1)
    #         coeff_batch = coeff_batch.reshape(coeff_batch.shape[0], key, self.nbasis) # shape: (J * nch_cols, nch_rows, nbasis)
    #         solution = jnp.einsum('ijkl, ijk -> ijl', basis, coeff_batch) # shape: (J * nch_cols, nch_rows, rgrid)
    #         solution += free_sol # add the free solution
    #         solution = solution.reshape( J, nch, nch, r_len) # shape: (J * nch_cols, nch_rows, rgrid) -> (J, nch_cols, nch_rows, rgrid)
    #         solutions_dict[key] = solution

    #     return solutions_dict
    

    # @staticmethod
    # def solve_wavefunctions_jit_per_shape(alpha, 
    #                                       alpha_sph,
    #                                       coefficients, 
    #                                       shapes, 
    #                                       basis_reshape, 
    #                                       free_sol, 
    #                                       lhs_fixed, 
    #                                       lhs_eim_diag, 
    #                                       lhs_eim_couplings, 
    #                                       rhs_fixed, 
    #                                       rhs_eim_diag, 
    #                                       rhs_eim_couplings,
    #                                       nbasis):
        
    #     coeff_sph, coeff_def = coefficients(alpha, alpha_sph)
    #     J, _, nch, r_len = shapes
    #     lhs = lhs_fixed + jnp.einsum('ijkl, l -> ijk', lhs_eim_diag, coeff_sph) + jnp.einsum('ijkl, l -> ijk', lhs_eim_couplings, coeff_def)
    #     rhs = rhs_fixed + jnp.einsum('ijl,  l ->  ij', rhs_eim_diag, coeff_sph) + jnp.einsum('ijl, l -> ij', rhs_eim_couplings, coeff_def) 
    #     coeff_batch = jnp.linalg.solve(lhs, -1 * rhs[..., None]).squeeze(-1)
    #     coeff_batch = coeff_batch.reshape(J * nch, nch, nbasis)
    #     solution = jnp.einsum('ijkl, ijk -> ijl', basis_reshape, coeff_batch)
    #     solution += free_sol
    #     solution = solution.reshape(J, nch, nch, r_len)
    #     solution = jnp.transpose(solution, (0, 2, 1, 3))
    #     return solution
    