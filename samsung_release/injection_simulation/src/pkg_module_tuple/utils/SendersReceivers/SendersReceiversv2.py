import typing as tp
import numpy as np

from injection_simulation.src.pkg_module_tuple import Array,Shape

def get_sr_from_elements(elements:Array[int,Shape['n_element, k=3,4']]
        ) -> tp.Tuple[Array[int,Shape['index,']],
                        Array[int,Shape['index,']]]:

        if elements.shape[1] == 4:
            # For tetrahedral elements, create 6 pairs (edges)
            pairs = np.concatenate([elements[:, [0,1]],
                                    elements[:, [0,2]],
                                    elements[:, [0,3]],
                                    elements[:, [1,2]],
                                    elements[:, [1,3]],
                                    elements[:, [2,3]],
                                ], axis=0)
        else:
            # For triangular elements, create 3 pairs (edges)
            pairs = np.concatenate([elements[:, [0,1]],
                                    elements[:, [0,2]],
                                    elements[:, [1,2]]
                                ], axis=0)
            
        # Sort pairs along axis 1 to get a canonical representation (min, max).
        pairs.sort(axis=1)
        
        # Use lexsort for a potentially faster way to find unique rows.
        # This sorts the array row-by-row, which is a prerequisite for the
        # efficient uniqueness check that follows.
        sorted_indices = np.lexsort((pairs[:, 1], pairs[:, 0]))
        sorted_pairs = pairs[sorted_indices]

        # Find unique rows by comparing adjacent rows in the sorted array.
        # This is a highly vectorized and efficient operation.
        unique_mask = np.concatenate(([True], np.any(sorted_pairs[1:] != sorted_pairs[:-1], axis=1)))
        unique_pairs = sorted_pairs[unique_mask]

        # After sorting, the first column is the smaller index (receiver) 
        # and the second is the larger index (sender).
        receivers, senders = unique_pairs[:, 0], unique_pairs[:, 1]
        
        # Create two-way connectivity
        senders_bi = np.concatenate([senders, receivers], axis=0)
        receivers_bi = np.concatenate([receivers, senders], axis=0)

        return senders_bi, receivers_bi