import numpy as np
from inelastic_wrapper_frescox import Frescox_Inelastic_Wrapper
from cc_couplings import CC_Couplings
from cc_constants import CC_Constants
from typing import List, Dict, Any, Tuple
from collections import defaultdict
from findiff import FinDiff


class CC_exact_solver:
    '''
    Class to solve the coupled-channels equations for a particular system using the FRESCOX reaction code.
    The system is set up once and then the equation are solved for different parameter values.
    '''
    def __init__(self, mass_t, charge_t, mass_p, charge_p, E_lab, E_states, I_states, J_tot_max, reaction_name, octopole=False):
        self.mass_t = mass_t
        self.charge_t = charge_t
        self.mass_p = mass_p
        self.charge_p = charge_p
        self.E_lab = E_lab
        self.E_states = E_states
        self.J_tot_max = J_tot_max
        self.reaction_name = reaction_name
        self.couplings = CC_Couplings(mass_t, mass_p, E_states, I_states, 1.0, 1.0, J_tot_max) ### parity set to 1+ 1+ ##### this is not doing anything anymore
        I_states = [np.abs(i) for i in I_states]  # Ensure I_states are positive
        self.I_states = I_states
        self.constants = CC_Constants(mass_t, mass_p, E_lab, E_states)                                                                                       ##### might be able to pass
        self.octopole = octopole
        self.cc_frescox_fwd, self.cc_frescox_bwd = self.create_wrapper_frescox()
        self.quantum_num_batched_dict, self.keys = self.generate_quantum_num_batched()
        self.hbar_2mu = self.constants.h2_mass
        self.E_batched, self.l_batched, self.k_batched, self.I_batched, _ = self.couplings.generate_energy_centrifugal_mom_batched(E_lab)
    def create_wrapper_frescox(self):

        #calculate the "backward" lab energy and the backward states
        E_lab_bwd = self.E_lab - (self.mass_p+self.mass_t)/self.mass_t* self.E_states[-1]
        bwd_ex = -1*np.array(self.E_states)
        bwd_ex = bwd_ex.tolist()

        if self.octopole:
            cc_frescox_fwd = Frescox_Inelastic_Wrapper( mass_t= self.mass_t,
                        charge_t= self.charge_t,
                        mom_states = self.I_states,
                        mass_p = self.mass_p,
                        charge_p = self.charge_p,
                        spin_p = 0.0,
                        E_lab = self.E_lab,
                        J_tot_max = self.J_tot_max,
                        J_tot_min = 0.0,
                        coulomb_r = 1.2,
                        reaction_name = f'{self.reaction_name}_fwd',
                        E_states = self.E_states,
                        octopole = self.octopole)
            
            cc_frescox_bwd = Frescox_Inelastic_Wrapper( mass_t= self.mass_t,
                        charge_t= self.charge_t,
                        mom_states = self.I_states[::-1],
                        mass_p = self.mass_p,
                        charge_p = self.charge_p,
                        spin_p = 0.0,
                        E_lab = E_lab_bwd,
                        J_tot_max = self.J_tot_max,
                        J_tot_min = 0.0,
                        coulomb_r = 1.2,
                        reaction_name = f'{self.reaction_name}_bwd',
                        E_states = bwd_ex,
                        octopole = self.octopole)
        else:
            cc_frescox_fwd = Frescox_Inelastic_Wrapper( mass_t= self.mass_t,
                        charge_t= self.charge_t,
                        mom_states = self.I_states,
                        mass_p = self.mass_p,
                        charge_p = self.charge_p,
                        spin_p = 0.0,
                        E_lab = self.E_lab,
                        J_tot_max = self.J_tot_max,
                        J_tot_min = 0.0,
                        coulomb_r = 1.2,
                        reaction_name = f'{self.reaction_name}_fwd',
                        E_states = self.E_states)
            
            cc_frescox_bwd = Frescox_Inelastic_Wrapper( mass_t= self.mass_t,
                        charge_t= self.charge_t,
                        mom_states = self.I_states[::-1],
                        mass_p = self.mass_p,
                        charge_p = self.charge_p,
                        spin_p = 0.0,
                        E_lab = E_lab_bwd,
                        J_tot_max = self.J_tot_max,
                        J_tot_min = 0.0,
                        coulomb_r = 1.2,
                        reaction_name = f'{self.reaction_name}_bwd',
                        E_states = bwd_ex)
        
        return cc_frescox_fwd, cc_frescox_bwd
    
    def run_frescox(self, alpha_array):
        '''
        Run the FRESCOX wrapper for the given alpha_array.
        The alpha_array is a 2D array where each row corresponds to a set of parameters.
        '''
        waves_fwd, keys_fwd = self.cc_frescox_fwd.frescox_run_inelastic_waves(alpha_array)
        waves_bwd, keys_bwd = self.cc_frescox_bwd.frescox_run_inelastic_waves(alpha_array)
        
        return waves_fwd, keys_fwd, waves_bwd, keys_bwd
    
    
    
    
    ######## main function to reconstruct the matrix solutions from the FRESCOX output ########
    def reconstruct_matrix_solutions(self, alpha_array):
        '''
        Reconstruct the matrix solutions from the FRESCOX output.
        The alpha_array is a 2D array where each row corresponds to a set of parameters.
        '''
        
        dict_batched_waves = {}
        dict_der_batched_waves = {}
        
        waves_fwd, keys_fwd, waves_bwd, keys_bwd = self.run_frescox(alpha_array)
        
        print(np.array(keys_fwd).shape)
        print(np.array(self.I_states).shape)
        new_keys_fwd = CC_exact_solver.replace_keys(list(self.I_states) , keys_fwd)
        new_keys_bwd = CC_exact_solver.replace_keys(list(self.I_states[::-1]) , keys_bwd)

        new_waves_list_fwd= CC_exact_solver.replace_frescox_keys_in_dict(waves_fwd, keys_fwd, new_keys_fwd)
        new_waves_list_bwd = CC_exact_solver.replace_frescox_keys_in_dict(waves_bwd, keys_bwd, new_keys_bwd)

        merged_dictionary_waves = CC_exact_solver.merge_dict_lists(new_waves_list_fwd, new_waves_list_bwd)

        
        for key in self.keys:
            quantum_arr = self.quantum_num_batched_dict[key]
            match_wave_arr, match_der_wave_arr = CC_exact_solver.match_couplings_to_waves(quantum_arr, merged_dictionary_waves)

            dict_batched_waves[key] = match_wave_arr
            dict_der_batched_waves[key] = match_der_wave_arr 

        return dict_batched_waves, dict_der_batched_waves
    

    def generate_quantum_num_batched(self):
        '''
        Generate the array of quantum numbers that are coupled in the CC equations.
        '''
        #generate the array of all the couplings, this is an inhomogeneous multi-dimensional array
        flat_couplings = self.couplings.matrix_J_flat()
        
        batched_dict = CC_exact_solver.group_by_shape_numpy_ready(flat_couplings)
        
        keys = list(batched_dict.keys())

        return batched_dict, keys
    
    
    
    @staticmethod
    def replace_keys(I_states, keys):
        '''
        Replace the frescox keys with more intuitive
        keys  that match the CC_code notation
        '''
        key_copy = keys.copy()

        for i, key in enumerate(key_copy):
            chan_num, I_index, l_f, j_f, J_tot, l_i, j_i = key
            key = np.array(key, dtype=float)

            idx = int(I_index) - 1  # convert 1-based to 0-based
            if 0 <= idx < len(I_states):
                key[1] = I_states[idx]
            else:
                raise ValueError(f"Invalid I_index = {I_index}, out of bounds for I_states = {I_states}")

            # if I_index == 1.0:
            #     key[1] = I_states[0]
            # if I_index == 2.0:
            #     key[1] = I_states[1]

            new_key = (l_f, float(key[1]), l_i, I_states[0], J_tot)

            key_copy[i] = new_key

        return key_copy

    @staticmethod
    def replace_frescox_keys_in_dict(wave_arr, old_keys, new_keys):
        '''
        Replace the keys in a dictionary of waves
        with new keys
        '''
        new_waves_list = []

        for data_dict in wave_arr:
            new_waves = {}
            for old_key, new_key in zip(old_keys, new_keys):
                if old_key in data_dict:
                    new_waves[new_key] = data_dict[old_key]
                else:
                    print(f"Warning: key {old_key} not found in dict")
            new_waves_list.append(new_waves)

        return new_waves_list
    
    @staticmethod
    def merge_dict_lists( 
        list1: List[Dict[Any, Any]],
        list2: List[Dict[Any, Any]]
    ) -> List[Dict[Any, Any]]:
        """
        Merge two lists of dictionaries element-wise.
        Values from list2 overwrite those from list1 on key conflicts.
    
        Args:
            list1: First list of dictionaries.
            list2: Second list of dictionaries.

        Returns:
            A list of merged dictionaries.
     """
        assert len(list1) == len(list2), "Both lists must have the same length."

        merged_list = []
        for d1, d2 in zip(list1, list2):
            merged = d1.copy()
            merged.update(d2)
            merged_list.append(merged)

        return merged_list
    
    

    @staticmethod
    def group_by_shape_numpy_ready(array_list):

        '''
        group an inhomogenerous list of numpy arrays by their dimensions. To be used in batching.
        '''
        shape_groups = defaultdict(list)
        order = []

        for arr in array_list:
            m = arr.shape[0]
            shape_groups[m].append(arr)
            if m not in order:
                order.append(m)

        grouped_arrays = {}
        for m in order:
            grouped_arrays[m] = np.stack(shape_groups[m], axis=0)  # shape (K_group, m, m, 5)

        return grouped_arrays
    
    @staticmethod
    def match_couplings_to_waves(quantum_numbers,
                                merged_waves_list,
                                r_dim = 8001, idx_chn_rad = False):
    
        """
        Match quantum number couplings to wave solution matrices.

        Args:
            quantum_numbers: 4D array-like of shape (K, A, B, 5), each element a wave solution label.
            merged_waves_list: list of dictionaries containing wave solutions keyed by quantum labels.
            r_dim: Number of radial grid points (default 8001).
            idx_chn_rad: Either False (full radial grid) or an integer index to extract a single point.

        Returns:
            Tuple:
                inhomogeneous_list_tot: List of Psi matrices for each J block.
                inhomogeneous_der_list_tot: Corresponding derivative matrices.
        """
    
        # Convert keys to tuples of floats
        arr_tuple = [
            [
                [tuple(map(float, wave_component)) for wave_component in channel_row]
                for channel_row in block
            ]
            for block in quantum_numbers
        ]

        rgrid = np.linspace(0, 40.0, r_dim)
        d_dx = FinDiff(0, rgrid[1] - rgrid[0])

        homogeneous_list_tot = []
        homogeneous_der_list_tot = []


        for merged_waves in merged_waves_list: ##loop over the parameters
            homogeneous_list_temp = []
            homogeneous_der_list_temp = []

            for matrix in arr_tuple:
                nch = len(matrix)
                if idx_chn_rad is not False:
                    # Evaluate at a single radius index
                    Psi = np.zeros((nch, nch), dtype=complex)
                    Psi_der = np.zeros((nch, nch), dtype=complex)

                    for i in range(nch):
                        for j in range(nch):
                            key = matrix[i][j]
                            if key in merged_waves:
                                wave = merged_waves[key]
                                wave_der = d_dx(wave)
                                Psi[i, j] = wave[idx_chn_rad]
                                Psi_der[i, j] = wave_der[idx_chn_rad]
                            else:
                                print(f"WARNING: Key {key} not found in merged waves")


                else:
                    # Use full radial grid
                    Psi = np.zeros((nch, nch, r_dim), dtype=complex)
                    Psi_der = np.zeros((nch, nch, r_dim), dtype=complex)

                    for i in range(nch):
                        for j in range(nch):
                            key = matrix[i][j]
                            if key in merged_waves:
                                wave = merged_waves[key]
                                Psi[i, j, :] = wave
                                Psi_der[i, j, :] = d_dx(wave)
                            else:
                                print(f"WARNING: Key {key} not found in merged waves")

                homogeneous_list_temp.append(Psi)
                homogeneous_der_list_temp.append(Psi_der)

            homogeneous_list_tot.append(homogeneous_list_temp)
            homogeneous_der_list_tot.append(homogeneous_der_list_temp)

        return np.array(homogeneous_list_tot), np.array(homogeneous_der_list_tot)