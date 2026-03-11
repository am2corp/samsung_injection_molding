# %%
import typing as tp

import numpy as np
import pandas as pd

from scipy.spatial import KDTree

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame
from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

import jax
import jax.numpy as jnp

# %%
class FeatProductDistanceInput(tp.NamedTuple):

    product_senders: Array[int,Shape['n_product_edge']]
    product_receivers: Array[int,Shape['n_product_edge']]
    product_edge_dist: Array[int,Shape['n_product_edge']]
    product_raw_idx: Array[int,Shape['n_product']]
    
    runner_dist: Array[float,Shape['n_runner']]
    runner_raw_idx: Array[int,Shape['n_runner']]

#%%

USE_JAX: bool = False
N_MAX_ITERATION:int = 200

class FeatProductDistance(tp.NamedTuple):

    product_dist: Array[float,Shape['n_product']]

    @classmethod
    def from_array(
        cls,
        product_senders: Array[int,Shape['n_product_edge']],
        product_receivers: Array[int,Shape['n_product_edge']],
        product_edge_dist: Array[int,Shape['n_product_edge']],
        product_raw_idx: Array[int,Shape['n_product']],
        runner_dist: Array[float,Shape['n_runner']],
        runner_raw_idx: Array[int,Shape['n_runner']],
    ) -> "FeatProductDistance":

        return cls.from_featdata(
            FeatProductDistanceInput(
                product_senders=product_senders,
                product_receivers=product_receivers,
                product_edge_dist=product_edge_dist,
                product_raw_idx=product_raw_idx,
                runner_dist=runner_dist,
                runner_raw_idx=runner_raw_idx
            )
        )

    @classmethod
    def from_featdata(
        cls,
        feat_data: FeatProductDistanceInput,
    ) -> "FeatProductDistance":

        senders, receivers = feat_data.product_senders, feat_data.product_receivers
        edge_dist = feat_data.product_edge_dist

        distance_init = cls._initialize_distance_vector(
            product_raw_idx=feat_data.product_raw_idx,
            runner_raw_idx=feat_data.runner_raw_idx,
            runner_dist=feat_data.runner_dist,
        )

        if np.isinf(distance_init).all():
            raise ValueError('Product node distance initialization failed. Check linker nodes (intersection node between runner/product)')

        if USE_JAX:
            # print("JAX COMPUTING")
            distance_arr_final = cls._compute_with_jax_scan(
                        distance_arr=distance_init,
                        senders=senders,
                        receivers=receivers,
                        edge_dist=edge_dist)

        else:
            distance_arr_final = cls._compute_with_njit_numpy(distance_arr=distance_init,
                                                        senders=senders,
                                                        receivers=receivers,
                                                        edge_dist=edge_dist)
        
        return cls(
            product_dist=distance_arr_final
        )
        

    @classmethod
    def _initialize_distance_vector(cls,
                                    product_raw_idx: Array[int,Shape['n_product']],
                                    runner_raw_idx: Array[int,Shape['n_runner']],
                                    runner_dist: Array[float,Shape['n_runner']]
                                    ) -> Array[float, Shape['n_product']]:
        
        """Create a distance vector for product nodes. It's filled with inf values except for linker node which are filled with runner_dist"""

        product_dist_se = pd.Series(data=[np.inf]*len(product_raw_idx),index=product_raw_idx)
        runner_dist_se = pd.Series(data=runner_dist,index=runner_raw_idx)

        linker_raw_idx = np.intersect1d(runner_dist_se.index, product_dist_se.index)

        product_dist_se.loc[linker_raw_idx] = runner_dist_se.loc[linker_raw_idx]
        product_dist_arr = product_dist_se.values

        return product_dist_arr

    @classmethod
    def _compute_with_njit_numpy(cls,
                                distance_arr: Array[float,Shape['n_node']],
                                senders: Array[int,Shape['n_edge']],
                                receivers: Array[int,Shape['n_edge']],
                                edge_dist: Array[float,Shape['n_edge']]
                                ) -> Array[float,Shape['n_node']]:
        
        n = len(distance_arr)

        for iteration in range(N_MAX_ITERATION):

            dist_prev = distance_arr

            dist_upd = snp.segment_min(distance_arr[senders] + edge_dist,
                                        segment_ids=receivers,
                                        num_segments=n)
            
            distance_arr = np.minimum(distance_arr,dist_upd)

            if np.allclose(distance_arr,dist_prev,rtol=1e-4):
                break

        return distance_arr
    
    @classmethod
    def _compute_with_jax_scan(cls,
                            distance_arr: Array[float,Shape['n_node']],
                            senders: Array[int,Shape['n_edge']],
                            receivers: Array[int,Shape['n_edge']],
                            edge_dist: Array[float,Shape['n_edge']]
                            ) -> Array[float,Shape['n_node']]:
        
        init_carry = dict(
            distance=distance_arr,
            senders=senders,
            receivers=receivers,
            edge_dist=edge_dist)        

        carry, _ =jax.lax.scan(cls._scan_fn,
            init=init_carry,
            length=N_MAX_ITERATION)
        
        return carry['distance']

    @staticmethod
    def _scan_fn(carry,input):

        # dist_prev = distance_arr
        distance_arr = carry['distance']
        senders,receivers = carry['senders'], carry['receivers']
        edge_dist = carry['edge_dist']

        num_segments = len(distance_arr)

        dist_upd = jax.ops.segment_min(distance_arr[senders] + edge_dist,
                                    segment_ids=receivers,
                                    num_segments=num_segments)
        
        distance_arr = jnp.minimum(distance_arr,dist_upd)

        carry['distance'] = distance_arr

        output = None

        return carry,output        
