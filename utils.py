import numpy as np
np.set_printoptions(threshold=np.inf)


def enlarge(mat, q, n, d=2):
    """
    Return the matrix mat applied to the qudit p in a system of n qudits
    Arguments:
    mat: matrix to enlarge in a system of qudits
    q: qudit at which the matrix is applied
    n: total number of qudits
    d: Number of levels of the qudit
    """

    matrix_list = [np.eye(d)]*(n-q-1) + [mat] + [np.eye(d)]*q
    tot_mat = 1

    for mat in matrix_list:
        tot_mat = np.kron(mat, tot_mat)

    return tot_mat

def combinations(dict_comp, length):
    """
    Return a list of all possible combinations with length and dictionary as input

    Arguments:
    dict_comp    - The alphabet of the dictionary
    param length - The length of the word
    """

    num_comb = len(dict_comp)**length
    # combs = np.zeros((num_comb, length), dtype=object)
    combs = [[None for _ in range(length)] for _ in range(num_comb)]

    def split_list(lst, chunk_size):

        return list(zip(*[iter(lst)] * chunk_size))

    for x in range(length):

        letter_pos = 0 #letter position in the alphabet
        
        splitted_list = split_list(list(range(num_comb)), len(dict_comp)**(length - (x+1)))

        for n_rows in splitted_list:

            for y in n_rows:
                
                combs[y][x] = dict_comp[letter_pos]

            letter_pos = (letter_pos + 1) % len(dict_comp)

    return combs

def is_prime(n):
    # Prime numbers must be greater than 1
    if n <= 1:
        return False

    # Check for factors from 2 up to the square root of n
    for i in range(2, int(n**0.5) + 1):
        if n % i == 0:
            return False  # Found a factor, so it's not prime

    return True # No factors found, it is prime
