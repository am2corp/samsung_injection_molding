#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.utils import SendersReceivers

#%%
class FeatSendersReceiversInput(tp.NamedTuple):

    element_index: Array[int,Shape['n_elements, 3']]
    node_index_to_keep: Array[int,Shape['n_nodes']]
    node_coordinates: Array[float,Shape['n_nodes ,xyz']] = None

#%%
class FeatSendersReceivers(tp.NamedTuple):

    senders: Array[int,Shape['n_edge']]
    receivers: Array[int,Shape['n_edge']]
    edge_vector: Array[float,Shape['n_edge, xyz']] = None

    @classmethod
    def from_array(cls,
                element_index: Array[int,Shape['n_elements,3']],
                node_index_to_keep:Array[int,Shape['n_nodes']],
                node_coordinates: Array[float,Shape['n_nodes ,xyz']]
                ) -> "FeatSendersReceivers":
        
        return cls.from_featdata(
            FeatSendersReceiversInput(
                element_index=element_index,
                node_index_to_keep=node_index_to_keep,
                node_coordinates=node_coordinates,
                )
        )

    @classmethod
    def from_featdata(cls, feat_data: FeatSendersReceiversInput) -> "FeatSendersReceivers":
        """
            Transform Element index into Senders/Receivers format and Keeping edges only for available node_index_to_keep
        """
        
        node_index_to_keep = feat_data.node_index_to_keep

        senders, receivers = SendersReceivers.get_sr_from_elements(elements=feat_data.element_index)
        senders_available = np.isin(senders,node_index_to_keep)
        receivers_available = np.isin(receivers,node_index_to_keep)
        sender_receiver_filter = np.logical_and(senders_available,receivers_available)

        senders_filter = senders[sender_receiver_filter]
        receivers_filter = receivers[sender_receiver_filter]

        # Change indices reference to the filtered ones
        translator = np.zeros(np.max(node_index_to_keep) + 1,dtype=int)
        translator[node_index_to_keep] = np.arange(len(node_index_to_keep))

        senders_translated = translator[senders_filter]
        receivers_translated = translator[receivers_filter]

        edge_vector = None
        if not feat_data.node_coordinates is None:
            edge_vector = feat_data.node_coordinates[receivers_translated] - feat_data.node_coordinates[senders_translated]

        return cls(
            senders=senders_translated,
            receivers=receivers_translated,
            edge_vector=edge_vector
        )