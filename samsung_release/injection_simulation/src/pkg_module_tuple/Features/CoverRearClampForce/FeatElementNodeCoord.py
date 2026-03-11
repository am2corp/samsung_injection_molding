#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

#%%
class RawDataCoordinatesEdgesProtocol(tp.Protocol):

    coordinates:pd.DataFrame
    edges:pd.DataFrame

#%%
class FeatElementNodeCoord(tp.NamedTuple):

    element_coordinates: Array[float, Shape['n_element, 3, xyz']]
    element_index: Array[int, Shape['n_element, 3']]
    node_coordinates: Array[int, Shape['n_node, xyz']]

    node_raw_index: Array[int,Shape['n_node']]

    @classmethod
    def from_rawdata(cls, raw_data: RawDataCoordinatesEdgesProtocol) -> "FeatElementNodeCoord":
        """Based on edge.csv indices, retrieve the node position, and the element positions.
            Also a new node index is generated instead of NodeIndex in raw files (array use purpose).
        """
        
        # Filter nodes and get element positions
        coordinates = raw_data.coordinates
        node_index = coordinates.index
        element_raw_index= raw_data.edges[raw_data.edges.isin(node_index).all(axis=1)]

        _flat_coord = coordinates.loc[element_raw_index.values.flatten()]
        element_coordinates = _flat_coord.values.reshape((-1, 3, 3))

        unique_id, element_index = np.unique(element_raw_index, return_inverse=True)
        element_index = element_index.reshape((-1,3))

        node_coordinates = coordinates.loc[unique_id].values

        return cls(
            element_coordinates=element_coordinates,
            element_index=element_index,
            node_coordinates=node_coordinates,
            node_raw_index=unique_id
        )
