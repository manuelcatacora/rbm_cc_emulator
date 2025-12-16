from cc_hf_frescox import CC_exact_solver
import numpy as np
from utils import Gamow_factor, lowest_idx_per_l, compute_free_solutions, D1_D2_matrix
import math

class CC_basis_frescox(CC_exact_solver):
    """
    Class for CC calculations using the FrescoX basis set.
    Inherits from CC_exact_solver.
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
                 training_array : np.ndarray,  
                 nbasis : int,
                 r_grid : np.ndarray = np.linspace(0.0, 40.0, 8001),
                 octopole: bool = False):
        
        

        super().__init__(mass_t, charge_t, mass_p, charge_p, E_lab, E_states, I_states, J_tot_max, reaction_name, octopole=octopole)
        I_states = [np.abs(i) for i in I_states]  # Ensure I_states are positive
        k_array = self.constants.k()
        self.training_array = training_array
        self.nbasis = nbasis
        self.I_max = max(np.array(I_states))
        self.l_max = math.ceil(J_tot_max + self.I_max + 1)
        self.lowest_idx_arr, self.normalization_arr = lowest_idx_per_l(self.l_max)
        self.free_dic, self.free_der_dic, self.free_der2_dic = compute_free_solutions(self.l_max, I_states, k_array)
        self.D1, self.D2 = D1_D2_matrix()
        self.saving_file = f'cc_training_{reaction_name}_{self.E_lab}'
        self.training_completed = False
        batched_dict = self.quantum_num_batched_dict
        ###################
        shapes_dict = {}
        params = len(training_array)
        J_max = J_tot_max + 1
        r_len = len(r_grid)
        print("loading only hardcoded for 0-2+ couplings ")
        for i, key in enumerate(self.keys):
            num_j = batched_dict.get(key).shape[0]
            shapes_dict[key] = (int(num_j), int(params), int(key), int(r_len))
        self.shapes_dict = shapes_dict
        ###################
    
    def train_and_process_solutions(self, optional_training = None, solve : bool = False):

        processed_waves_dic = {}
        shapes_dict = {}

        if optional_training is not None:
            parameters = optional_training
        else:
            parameters = self.training_array

        waves_batched_dic, _ = self.reconstruct_matrix_solutions(parameters)

        for key in self.keys:
            quantum_num_matrix = self.quantum_num_batched_dict.get(key)
            sol_matrix = waves_batched_dic.get(key).transpose((1, 0, 2, 3, 4)) #params, J, nch_rows, nch_cols, rgrid -->  J, params, nch_rows, nch_cols, rgrid
            rescaled_sol_matrix = np.zeros_like(sol_matrix)
            
            for J in range(sol_matrix.shape[0]):
                for param in range(sol_matrix.shape[1]):
                    for i in range(sol_matrix.shape[2]):
                        l_f, I_f, l_i, I_i, _ = quantum_num_matrix[J, i, i]
                        assert l_f == l_i, "l_f and l_i must be equal for the elastic channel"
                        assert I_f == I_i, "I_f and I_i must be equal for the elastic channel"
                        #print(l_f, I_f, l_i, I_i, J)
                        idx = self.lowest_idx_arr[l_f]
                        free_sol = self.free_dic.get((l_f, I_f))
                        #free_sol = self.normalization_arr[l_f] * free_sol / free_sol[idx]
                        wave_diag = sol_matrix[J, param, i, i, :]
                        scaling_factor = self.normalization_arr[l_f] / wave_diag[idx]
                        wave_sol_vec = scaling_factor * sol_matrix[J, param, :, i, :]
                        rescaled_sol_matrix[J, param, :, i, :] = wave_sol_vec
                        if solve:
                            rescaled_sol_matrix[J, param, i, i, :] = rescaled_sol_matrix[J, param, i, i, :]
                        else:
                            rescaled_sol_matrix[J, param, i, i, :] = rescaled_sol_matrix[J, param, i, i, :]  - free_sol

            processed_waves_dic[key] = rescaled_sol_matrix
            J, params, nch_rows, nch_cols, rgrid = rescaled_sol_matrix.shape
            shapes_dict[key] = (J, params, nch_rows, rgrid)

        if solve:
            return processed_waves_dic
        
        else:
            CC_basis_frescox.save_load_training_solutions(self.keys, self.saving_file, shapes_dict, solutions_dict = processed_waves_dic,  load = False)
            self.shapes_dict = shapes_dict
            self.training_completed = True

            return processed_waves_dic

        
    
    def extract_basis_set(self, nbasis: int, optional_training=None, load_from_file: bool = False):

        if optional_training is not None:
            parameters = optional_training
            processed_waves_dic = self.train_and_process_solutions(parameters)
        else:
            if self.training_completed is False and load_from_file is False:
                print('WARNING: No processed waves found. Training and processing solutions with instance training array...')
                processed_waves_dic = self.train_and_process_solutions()
            
            elif self.training_completed is False and load_from_file is True:
                print('WARNING: No processed waves found in instance. Loading training solutions directly from file...')
                processed_waves_dic = CC_basis_frescox.save_load_training_solutions(self.keys, self.saving_file, self.shapes_dict, load = True)
            
            elif self.training_completed is True:
                print('WARNING: Training already completed. Loading training solutions from updated file...')
                processed_waves_dic = CC_basis_frescox.save_load_training_solutions(self.keys, self.saving_file, self.shapes_dict, load = True)
        
        D1 = self.D1
        D2 = self.D2
        cc_basis_dic = {}
        cc_d2_basis_dic ={}
        cc_d1_basis_dic = {}
        sing_vals_dic = {}
        #Extract the basis set from the processed waves
        for key in self.keys:
            processed_matrices = processed_waves_dic[key]
            #J, params, nch_rows, nch_cols, rgrid --> J, nch_cols, nch_rows, params, rgrid
            processed_matrices_transposed = processed_matrices.transpose((0, 3, 2, 1, 4)) 
            J, nch_cols, nch_rows, params, rgrid = processed_matrices_transposed.shape 
            basis_array = np.zeros((J * nch_rows * nch_cols, nbasis, rgrid), dtype=np.complex128)
            d1_basis_array = np.zeros((J * nch_rows * nch_cols, nbasis, rgrid), dtype=np.complex128)
            d2_basis_array = np.zeros((J * nch_rows * nch_cols, nbasis, rgrid), dtype=np.complex128)
            sing_vals_arr = np.zeros((J * nch_rows * nch_cols, nbasis), dtype=np.float64)
            #Reshape J, params, nch_rows, nch_cols, rgrid --> J * nch_cols * nch_rows, params, rgrid
            reshaped_processed_matrices = processed_matrices_transposed.reshape((J* nch_cols * nch_rows, params, rgrid))
            for i, wave_arr in enumerate(reshaped_processed_matrices):
                u, s, v = np.linalg.svd(wave_arr.T, full_matrices=False)
                basis = u[ :, :nbasis]
                basis_array[i, :, :] = basis.T
                d1_basis_array[i, :, :] = basis.T @ D1.T
                d2_basis_array[i, :, :] = basis.T @ D2.T
                sing_vals_arr[i, :] = s[:nbasis]
            # d1_basis_array = basis_array @ D1.T.toarray()
            # d2_basis_array = basis_array @ D2.T.toarray()
            basis_array_re = basis_array.reshape((J, nch_cols, nch_rows, nbasis, rgrid)) #reshape -> J, nch_cols, nch_rows, nbasis, rgrid
            d1_basis_array_re = d1_basis_array.reshape((J, nch_cols, nch_rows, nbasis, rgrid)) #reshape -> J, nch_cols, nch_rows, nbasis, rgrid
            d2_basis_array_re = d2_basis_array.reshape((J, nch_cols, nch_rows, nbasis, rgrid)) #reshape -> J, nch_cols, nch_rows, nbasis, rgrid
            sing_vals_arr_re = sing_vals_arr.reshape((J, nch_cols, nch_rows, nbasis))

            cc_basis_dic[key] = basis_array_re 
            cc_d1_basis_dic[key] = d1_basis_array_re
            cc_d2_basis_dic[key] = d2_basis_array_re
            sing_vals_dic[key] = sing_vals_arr_re
        
        return cc_basis_dic, cc_d1_basis_dic, cc_d2_basis_dic, sing_vals_dic

    @staticmethod
    def save_load_training_solutions(keys, name, shapes_dict, solutions_dict = None,  load: bool =False):
        if load:
            solutions_dict = {}
            for key in keys:
                file = name + f'_{key}.npy'
                J, params, nch, rgrid = shapes_dict.get(key)
                try:
                    solutions_array = np.load(file, allow_pickle=True)
                    print(f'Successfully loaded solutions from {name}_{key}.npy')
                    solutions_array = solutions_array.reshape(J, params, nch, nch, rgrid)
                    solutions_dict[key] = solutions_array
                except FileNotFoundError:
                    print(f'File {name}_{key}.npy not found. Please check the path and try again.')
                    return None
            return solutions_dict
            
        else:
            for key in keys:
                J, params, nch, rgrid = shapes_dict.get(key)
                file = name + f'_{key}.npy'
                homogeneous_solutions = solutions_dict.get(key)
                homogeneous_solutions = homogeneous_solutions.reshape(J * params * nch * nch, rgrid)
                np.save(file, homogeneous_solutions)
                print(f'Successfully saved solutions to {file}')
            return None
    


    
    # @staticmethod
    # def eim_couplings_integral(fill_matrix_eim, matrix_eim_def, cols, nch_rows, basis):
    #     '''
    #     integrate over the radial coordinates the interaction martrix elements that generate
    #     the couplings
    #     @params:
    #     - fill_matrix_eim: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis, eim_basis)
    #     - matrix_eim_def: interaction matrix of shape (nch_rows, nch_cols, eim_basis, rgrid)
    #     - cols: columns of the basis set of shape (nch_rows, basis, rgrid)
    #     - nch_rows: number of channels
    #     - basis: number of basis functions
    #     '''
    #     for c_idx in range(nch_rows):
    #         basis_cols = cols[c_idx, :, :]                                                  #shape: (basis, rgrid)
    #         for r_idx in range(nch_rows):
    #             basis_rows = cols[r_idx, :, :]                                              #shape: (basis, rgrid)
    #             eim = matrix_eim_def[r_idx, c_idx, :, :]                                    #shape: (eim_basis, rgrid)
    #             rhs = basis_cols[:, np.newaxis, :] * eim[np.newaxis, :, :]                  #shape: (basis, eim_basis, rgrid)  
    #             integral = np.einsum('ij,klj->ikl', basis_rows, rhs)                        #shape: (basis, basis, eim_basis)
    #             fill_matrix_eim[r_idx * basis : (r_idx +1) * basis, c_idx * basis : (c_idx + 1) * basis, :] = integral  

    #     return fill_matrix_eim
    
    # @staticmethod
    # def eim_diag_integral(fill_matrix_eim, eim_sph, cols, nch_rows, basis):
    #     '''
    #     integrate over the radial coordinates the diagonal interaction martrix elements
    #     @params:
    #     - fill_matrix_eim: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis, eim_basis)
    #     - eim_sph: eim interpolation matrix of shape (eim_basis, rgrid)
    #     - cols: columns of the basis set of shape (nch_rows, basis, rgrid
    #     - nch_rows: number of channels
    #     - basis: number of basis functions
    #     '''

    #     for r_idx in range(nch_rows):
    #         basis_rows = cols[r_idx, :, :]                                  #shape: (basis, rgrid)
    #         eim = eim_sph[:, :]                                             #shape: (eim_basis, rgrid)
    #         rhs = basis_rows[:, np.newaxis, :] * eim[np.newaxis, :, :]      #shape: (basis, eim_basis, rgrid)
    #         integral = np.einsum('ij,klj->ikl', basis_rows, rhs)            #shape: (basis, basis, eim_basis)
    #         fill_matrix_eim[r_idx * basis : ( r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis, :] = integral

    #     return fill_matrix_eim

    # @staticmethod
    # def centrifugal_integral(fill_matrix, centri_arr, cols, nch_rows, basis, hbar_2mu):
    #     '''
    #     @params:
    #     - fill_matrix: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis)
    #     - centri_arr: centrifugal potential array of shape (nch_rows, rgrid)
    #     - cols: columns of the basis set of shape (nch_rows, basis, rgrid
    #     - nch_rows: number of channels
    #     - basis: number of basis functions
    #     - hbar_2mu: constant hbar/(2*mu) where mu is the reduced mass of the system
    #     '''
    #     for r_idx in range(nch_rows):
    #         basis_rows = cols[r_idx, :, :]                               #shape: (basis, rgrid)
    #         centri = hbar_2mu * centri_arr[r_idx,:]                      #shape: (rgrid)
    #         rhs = basis_rows * centri[np.newaxis, :]                     #shape: (basis, rgrid)
    #         integral = np.einsum('ij,kj->ik',basis_rows, rhs )           #shape: (basis, basis)
    #         fill_matrix[r_idx * basis : (r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis] = integral

    #     return fill_matrix
    
    # @staticmethod
    # def d2_integral(fill_matrix, cols, d2_cols, nch_rows, basis, hbar_2mu):
    #     '''
    #     @params:
    #     - fill_matrix: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis)
    #     - cols: columns of the basis set of shape (nch_rows, basis, rgrid
    #     - d2_cols: second derivative of the columns of the basis set of shape (nch_rows, basis, rgrid)
    #     - nch_rows: number of channels
    #     - basis: number of basis functions
    #     - hbar_2mu: constant hbar/(2*mu) where mu is the reduced mass of the system
    #     '''
    #     for r_idx in range(nch_rows):
    #         basis_rows = cols[r_idx, :, :]                                #shape: (basis, rgrid)
    #         rhs = -hbar_2mu * d2_cols[r_idx, :, :]                        #shape: (basis, rgrid)
    #         integral = np.einsum('ij,kj->ik', basis_rows, rhs)            #shape: (basis, basis)
    #         fill_matrix[r_idx * basis : (r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis] = integral

    #     return fill_matrix
    
    # @staticmethod
    # def energy_integrals(fill_matrix, Energy, cols, nch_rows, basis):
    #     '''
    #     @params:
    #     - fill_matrix: matrix to fill with the integral values with shape (nch_rows*basis, nch_rows*basis)
    #     - Energy: energy of the incoming channel of shape (nch_rows, )
    #     - cols: columns of the basis set of shape (nch_rows, basis, rgrid
    #     - nch_rows: number of channels
    #     - basis: number of basis functions
    #     '''

    #     for r_idx in range(nch_rows):
    #         basis_rows = cols[r_idx, :, :]                                 #shape: (basis, rgrid)
    #         rhs = -Energy[r_idx] * basis_rows                              #shape: (basis, rgrid)
    #         integral = np.einsum('ij,kj->ik', basis_rows, rhs)             #shape: (basis, basis)
    #         fill_matrix[r_idx * basis : (r_idx + 1) * basis, r_idx * basis : (r_idx + 1) * basis ] = integral

    #     return fill_matrix

    # @staticmethod
    # def remnant_energy_integral(v_fill, incoming_idx, Energy, centri_arr,  cols, free_sol, d2_free_sol, basis, hbar_2mu):
    #     '''
    #     @params:
    #     v_fill: vector to fill with the integral values with shape (nch_rows * basis, )
    #     incoming_idx: index of the incoming channel
    #     Energy: energy of the incoming channel of shape (nch_rows, )
    #     centri_arr: centrifugal potential array of shape (nch_rows, rgrid)
    #     cols: columns of the basis set of shape (nch_rows, basis, rgrid)
    #     free_sol: free solution of shape (nch_rows, rgrid)
    #     d2_free_sol: second derivative of the free solution of shape (nch_rows, rgrid)
    #     basis: number of basis functions
    #     hbar_2mu: constant hbar/(2*mu) where mu is the reduced mass of the system
    #     '''
    #     basis_rows = cols[incoming_idx, :, :]                               #shape: (basis, rgrid)
    #     rhs = -Energy[incoming_idx] * free_sol[incoming_idx, :] - hbar_2mu * d2_free_sol[incoming_idx, :] + hbar_2mu * centri_arr[incoming_idx, :] * free_sol[incoming_idx, :] #shape:(rgrid)
    #     integral = np.einsum('ij,j->i', basis_rows, rhs )
    #     v_fill[incoming_idx * basis : (incoming_idx + 1) * basis] = integral
    #     return v_fill

    # @staticmethod
    # def remnant_eim_diag_integral(v_fill_eim, incoming_idx, eim_sph, cols, free_sol, basis):
    #     '''
    #     @params:
    #     free_v_fill: vector to fill with the integral values with shape (nch_rows * basis, eim_basis)
    #     incoming_idx: index of the incoming channel
    #     eim_sph: eim interpolation matrix of shape (eim_basis, rgrid)
    #     cols: columns of the basis set of shape (nch_rows, basis, rgrid)
    #     free_sol: free solution of shape (nch_rows, rgrid)
    #     '''
    #     basis_rows = cols[incoming_idx, :, :]                                           #shape: (basis, rgrid)
    #     rhs = free_sol[incoming_idx, np.newaxis, :] * eim_sph[ :, :]                    #shape: (eim_basis, rgrid)
    #     integral = np.einsum('ij,kj->ik', basis_rows, rhs)                              # shape: (basis, eim_basis)
    #     v_fill_eim[incoming_idx * basis : (incoming_idx + 1) * basis, :] = integral     #shape: (nch_rows * basis, eim_basis)

    #     return v_fill_eim

    # @staticmethod
    # def remnant_coupling_integral(v_fill_eim, incoming_idx, matrix_eim_def, cols, free_sol, nch_rows, basis):
    #     '''
    #     @params: 
    #     incoming_idx: index of the incoming channel
    #     matrix_eim_def: interaction matrix of shape (nch_rows, nch_cols, eim_basis, rgrid)
    #     cols: columns of the basis set of shape (nch_rows, basis, rgrid)
    #     free_sol: free solution of shape (nch_rows, rgrid)
    #     nch_rows: number of channels
    #     basis: number of basis functions
    #     '''
    #     for r_idx in range(nch_rows):
    #         basis_rows = cols[r_idx, :, :]                                          #shape: (basis, rgrid)
    #         eim = matrix_eim_def[r_idx, incoming_idx, :, :]                         #shape: (eim_basis, rgrid)
    #         rhs = free_sol[incoming_idx, np.newaxis, :] * eim                       #shape: (eim_basis, rgrid)
    #         integral = np.einsum('ij, kj -> ik', basis_rows, rhs)                   #shape: (basis, eim_basis)
    #         v_fill_eim[r_idx * basis : (r_idx + 1) * basis, :] = integral           #shape: (nch * basis, eim_basis)

    #     return v_fill_eim
    
    # @staticmethod
    # def save_load_training_solutions(keys, name, shapes_dict, solutions_dict = None,  load: bool =False):
    #     if load:
    #         solutions_dict = {}
    #         for key in keys:
    #             file = name + f'_{key}.npy'
    #             J, params, nch, rgrid = shapes_dict.get(key)
    #             try:
    #                 solutions_array = np.load(file, allow_pickle=True)
    #                 print(f'Successfully loaded solutions from {name}')
    #                 solutions_array = solutions_array.reshape(J, params, nch, nch, rgrid)
    #                 solutions_dict[key] = solutions_array
    #             except FileNotFoundError:
    #                 print(f'File {name} not found. Please check the path and try again.')
    #                 return None
    #         return solutions_dict
            
    #     else:
    #         for key in keys:
    #             J, params, nch, rgrid = shapes_dict.get(key)
    #             file = name + f'_{key}.npy'
    #             homogeneous_solutions = solutions_dict.get(key)
    #             homogeneous_solutions = homogeneous_solutions.reshape(J * params * nch * nch, rgrid)
    #             np.save(file, homogeneous_solutions)
    #             print(f'Successfully saved solutions to {file}')
    #         return None