# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import SendersReceivers as sr

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime.FeatNodeCoordinateType import FeatNodeCoordinateType

# %%

class FeatProductElementSenderReceiver(tp.NamedTuple):
    
    product_coordinates: Array[float, Shape['n_product, xyz']]
    product_senders: Array[int,Shape['n_product_edge']]
    product_receivers: Array[int,Shape['n_product_edge']]
    product_edge_dist:Array[float,Shape['n_product_edge']]

    product_raw_senders: Array[int,Shape['n_product_edge']]
    product_raw_receivers: Array[int,Shape['n_product_edge']]
    product_raw_idx: Array[int,Shape['n_product']]

    @classmethod
    def from_featdata(
        cls, feat_data: FeatNodeCoordinateType
    ) -> "FeatProductElementSenderReceiver":

        edges = feat_data.edges_filtered
        node_raw_idx = feat_data.node_raw_idx

        senders_raw,receivers_raw = sr.get_sr_from_elements(elements=edges)

        coordinates = pd.DataFrame(data=feat_data.node_coordinates,
                    index=node_raw_idx)

        edge_dist = np.linalg.norm(
            coordinates.loc[senders_raw].values - coordinates.loc[receivers_raw].values,
            axis=-1
            )

        product_raw_idx = feat_data.node_raw_idx[feat_data.node_type[:,[1,2]].sum(1)>=1] 

        product_senders = np.searchsorted(product_raw_idx,senders_raw)
        product_receivers = np.searchsorted(product_raw_idx,receivers_raw)

        product_coordinates = coordinates.loc[product_raw_idx].values

        return cls(
            product_coordinates=product_coordinates,
            product_raw_senders=senders_raw,
            product_raw_receivers=receivers_raw,
            product_edge_dist=edge_dist,
            product_senders=product_senders,
            product_receivers=product_receivers,
            product_raw_idx=product_raw_idx
        )