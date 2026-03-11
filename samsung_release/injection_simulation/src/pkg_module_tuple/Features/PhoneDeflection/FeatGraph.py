# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import SendersReceivers as sr

from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

#%%
class FeatGraphInput(tp.NamedTuple):

    product_elements: Array[int,Shape['n_elements, tet4']]
    product_coordinates: Array[float,Shape['n_nodes, xyz']]
    product_is_linker: Array[int,Shape['n_nodes']]

#%%
class FeatGraph(tp.NamedTuple):

    """
        Senders/Receivers frome elemnt + Distance from the gates.
        Different from FillTime distance since it computes only the distance between gates-product_nodes without runner distance.
    """

    product_senders: Array[int,Shape['n_edges']]
    product_receivers: Array[int,Shape['n_edges']]

    product_distance: Array[float,Shape['n_nodes']]

    N_MAX_ITERATION=200

    @classmethod
    def from_array(
        cls,
        product_elements: Array[int,Shape['n_elements, tet4']],
        product_coordinates: Array[float,Shape['n_nodes, xyz']],
        product_is_linker: Array[int,Shape['n_nodes']],
    ) -> "FeatGraph":
        
        return cls.from_featdata(
            feat_data=FeatGraphInput(
                product_elements=product_elements,
                product_coordinates=product_coordinates,
                product_is_linker=product_is_linker,
            )
        )

    @classmethod
    def from_featdata(
        cls,
        feat_data: FeatGraphInput
    ) -> "FeatGraph":

        elements = feat_data.product_elements
        coordinates = feat_data.product_coordinates

        senders, receivers = sr.get_sr_from_elements(elements=elements)

        edge_dist = np.linalg.norm(
            coordinates[senders] - coordinates[receivers],
            axis=-1
            )
        
        distance_arr = cls._initialize_dist_arr(
            is_linker=feat_data.product_is_linker
        )

        distance_arr = cls._compute_distance_with_njit_numpy(
            distance_arr=distance_arr,
            senders=senders,
            receivers=receivers,
            edge_dist=edge_dist
        )

        return cls(
            product_senders = senders,
            product_receivers=receivers,
            product_distance=distance_arr
        )
    
    @classmethod
    def _initialize_dist_arr(cls,
                            is_linker:Array[int,Shape['n_node']]):
        
        dist_arr = np.full(shape=len(is_linker),fill_value=np.inf)
        dist_arr[is_linker==1] = 0.

        return dist_arr

    @classmethod
    def _compute_distance_with_njit_numpy(cls,
                                distance_arr: Array[float,Shape['n_node']],
                                senders: Array[int,Shape['n_edge']],
                                receivers: Array[int,Shape['n_edge']],
                                edge_dist: Array[float,Shape['n_edge']]
                                ) -> Array[float,Shape['n_node']]:
        
        n = len(distance_arr)

        for iteration in range(cls.N_MAX_ITERATION):

            dist_prev = distance_arr

            dist_upd = snp.segment_min(distance_arr[senders] + edge_dist,
                                        segment_ids=receivers,
                                        num_segments=n)
            
            distance_arr = np.minimum(distance_arr,dist_upd)

            if np.allclose(distance_arr,dist_prev,rtol=1e-4):
                break

        return distance_arr