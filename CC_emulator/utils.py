from cc_asymptotics import free_solution, free_solution_prime
import numpy as np
from findiff import FinDiff

def Gamow_factor(l, eta):
    r"""This returns the... Gamow factor.
    See [Wikipedia](https://en.wikipedia.org/wiki/Gamow_factor).

    Parameters:
        l (int): angular momentum
        eta (float): Sommerfeld parameter (see
            [Wikipedia](https://en.wikipedia.org/wiki/Sommerfeld_parameter))

    Returns:
        C_l (float): Gamow factor

    """
    if eta == 0.0:
        if l == 0:
            return 1
        else:
            return 1 / (2 * l + 1) * Gamow_factor(l - 1, 0)
    elif l == 0:
        return np.sqrt(2 * np.pi * eta / (np.exp(2 * np.pi * eta) - 1))
    else:
        return np.sqrt(l**2 + eta**2) / (l * (2 * l + 1)) * Gamow_factor(l - 1, eta)

def lowest_idx_per_l(l_max: int, xgrid: np.ndarray = np.linspace(0, 40.0, 8001), tolerance: float = 1e-5):
    """
    For each angular momentum l, find the lowest index in xgrid where:
        Gamow_factor(l, r) * r^{l+1} > tolerance
    This avoids integrating from regions where the wavefunction is numerically negligible.
    """
    lowest_idx_arr = []
    normalization_arr = []
    l_max = int(l_max)

    for l in range(l_max + 1):
        idx = 0
        gamow = Gamow_factor(l, 0)
        while idx < len(xgrid):
            r = xgrid[idx]
            g = gamow * (r ** (l + 1))
            if np.abs(g) >= tolerance:
                break
            idx += 1
        #now recalculate the index in the correct condition
        r_f = xgrid[idx]
        g_f = gamow * (r_f ** (l + 1))

        lowest_idx_arr.append(idx)
        normalization_arr.append(g_f)

    return lowest_idx_arr, normalization_arr



def compute_free_solutions(l_max: int, I_states: np.ndarray, k_states_com: np.ndarray, 
                           xgrid: np.ndarray = np.linspace(0.000, 40.0, 8001)):
    
    idx_arr, normalization_arr = lowest_idx_per_l(l_max, xgrid)
    d2_dx2  = FinDiff(0, xgrid[1] - xgrid[0],acc=12)**2
    d_dx = FinDiff(0, xgrid[1] - xgrid[0],acc=12)
    free_solutions_dic = {}
    der_free_solutions_dic = {}
    der_2_free_solutions_dic = {}

    if xgrid[0] == 0.0:
        xgrid[0] = 1e-12


    assert len(I_states) == len(k_states_com), "I_states and k_states_com must have the same length"
    l_max = int(l_max)
    for l in range(l_max + 1):
        idx = idx_arr[l]
        normalization = normalization_arr[l]
        for i, I_f  in enumerate(I_states):
            k = k_states_com[i]
            key = (l, I_f)
            free_sol = free_solution(xgrid, l, k)
            #free_sol_prime = normalization * free_solution_prime(xgrid, l, k) / free_sol[idx]
            free_sol  = normalization * free_sol / free_sol[idx] ######### temorarily removed
            free_solutions_dic[key] = free_sol
            der_free_solutions_dic[key] = d_dx(free_sol)
            der_2_free_solutions_dic[key] = d2_dx2(free_sol)
    
    return free_solutions_dic, der_free_solutions_dic, der_2_free_solutions_dic
    
def D1_D2_matrix(xgrid: np.ndarray = np.linspace(0.000, 40.0, 8001), acc: int = 12):

    '''
    Generate the first and second derivative matrices for a given xgrid.
    ways this can be used:
       arr.shape = (xgrid) --> d2_arr = D2 @ arr
       arr.shape = (n, xgrid) --> d2_arr = arr @ D2.T
    '''

    d2_dx2  = FinDiff(0, xgrid[1] - xgrid[0],acc=acc)**2
    d1_dx1  = FinDiff(0, xgrid[1] - xgrid[0],acc=acc)

    D2 = d2_dx2.matrix(xgrid.shape)
    D1 = d1_dx1.matrix(xgrid.shape)

    return D1, D2