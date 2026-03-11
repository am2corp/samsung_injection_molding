import typing as tp
import numpy as np

from injection_simulation.src.pkg_module_tuple import Array,Shape

def get_sr_from_elements(elements:Array[int,Shape['n_element, k=3']]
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
            
        # receivers = np.min(pairs, axis=1)
        # senders = np.max(pairs, axis=1)
        # packed_elements = np.stack([senders, receivers], axis=1,dtype=int)
        packed_elements = np.sort(pairs,axis=1)

        # Remove duplicates and unpack
        unique_elements = np.unique(packed_elements, axis=0).astype(int)
        senders, receivers = unique_elements[:, 0], unique_elements[:, 1]
        
        # Create two-way connectivity
        senders_bi = np.concatenate([senders, receivers], axis=0)
        receivers_bi = np.concatenate([receivers, senders], axis=0)

        return senders_bi, receivers_bi