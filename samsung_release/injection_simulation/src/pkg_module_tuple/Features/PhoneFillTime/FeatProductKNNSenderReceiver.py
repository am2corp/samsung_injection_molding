# %%
import typing as tp

import numpy as np
import pandas as pd

from scipy.spatial import KDTree

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame
from injection_simulation.src.pkg_module_tuple.utils import segment_numpy as snp

import jax

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime.FeatNodeCoordinateType import FeatNodeCoordinateType

# %%

class FeatProductKNNSenderReceiver(tp.NamedTuple):

    # Inidices when only product-nodes are extracted
    product_coordinates: Array[float, Shape['n_product, xyz']]
    product_senders: Array[int,Shape['n_product_edge']]
    product_receivers: Array[int,Shape['n_product_edge']]
    product_edge_dist: Array[float,Shape['n_product_edge']]

    # Indices corresponding to the initial NodeIndex from data
    product_raw_senders: Array[int,Shape['n_product_edge']]
    product_raw_receivers: Array[int,Shape['n_product_edge']]

    product_raw_idx: Array[int,Shape['n_product']]

    @classmethod
    def from_featdata(
        cls, 
        feat_data: FeatNodeCoordinateType,
        k_neighbors: int = 30,
    ) -> "FeatProductKNNSenderReceiver":

        # Retrieve Product nodes coordinates

        node_df = pd.DataFrame(feat_data.node_coordinates,
                    index=feat_data.node_raw_idx,
                    columns=[['X','Y','Z']])
        product_node_df = node_df[feat_data.node_type[:,[1,2]].sum(1)>=1] 

        kdt = KDTree(data=product_node_df[['X','Y','Z']].values)

        dist,knearest = kdt.query(x=product_node_df[['X','Y','Z']].values,
                                    k=k_neighbors+1)

        receivers = np.tile(knearest[:,:1],reps=(1,k_neighbors)).flatten()
        senders = knearest[:,1:].flatten()
        edge_dist = dist[:,1:].flatten()

        senders_raw_idx = product_node_df.index[senders]
        receivers_raw_idx = product_node_df.index[receivers]

        product_coordinates = product_node_df[['X','Y','Z']].values

        return cls(
            
            product_coordinates=product_coordinates,
            product_senders=senders,
            product_receivers=receivers,
            product_edge_dist=edge_dist,

            product_raw_senders=senders_raw_idx,
            product_raw_receivers=receivers_raw_idx,

            product_raw_idx=product_node_df.index.values,
        )

