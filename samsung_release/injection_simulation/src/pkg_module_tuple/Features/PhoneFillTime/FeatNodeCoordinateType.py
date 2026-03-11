# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame


# %%
class RawDataNodeElmentProtocol(tp.Protocol):

    coordinates: pd.DataFrame
    edges: pd.DataFrame
    element_1d: pd.DataFrame

# %%
class FeatNodeCoordinateType(tp.NamedTuple):

    node_coordinates: Array[float, Shape["n_node, xyz"]]
    node_type: Array[bool, Shape["n_node, runner/product/linker"]]
    node_raw_idx: Array[int, Shape['n_node']]
    edges_filtered: Array[int,Shape['n_element, 4']]

    @classmethod
    def from_rawdata(
        cls, raw_data: RawDataNodeElmentProtocol
    ) -> "FeatNodeCoordinateType":

        element_1d = raw_data.element_1d
        coordinates = raw_data.coordinates
        edges = raw_data.edges

        node_idx, node_runner_idx, node_product_idx = cls._filter_nodes(
            coordinates=coordinates, element_1d=element_1d, edges=edges
        )

        node_df = coordinates.loc[node_idx]
        node_df.loc[node_runner_idx,'IsRunner'] = 1
        node_df.loc[node_product_idx,'IsProduct'] = 1
        node_df['IsLinker'] = node_df['IsRunner'] + node_df['IsProduct']
        node_df.loc[node_df['IsLinker']==2,['IsRunner','IsProduct']] = 0

        node_coordinates = node_df[['X','Y','Z']].values
        node_type = node_df[['IsRunner','IsProduct','IsLinker',]].fillna(0).astype(bool).values

        edges_filtered = edges[edges.isin(node_idx)].values

        return cls(
            node_coordinates=node_coordinates,
            node_type=node_type,
            node_raw_idx=node_idx,
            edges_filtered=edges_filtered
        )

    @classmethod
    def _filter_nodes(
        cls, coordinates: pd.DataFrame, element_1d: pd.DataFrame, edges: pd.DataFrame
    ) -> tp.Tuple[
        Array[int, Shape["n_node_total"]],
        Array[int, Shape["n_node_runner"]],
        Array[int, Shape["n_node_product"]],
    ]:
        """Selecting nodes available in (coordintates and element_1d) or (coordinates and edges)

        Return 
            - all_node_index
            - runner node index
            - product node index
        """

        coordinates_idx = coordinates.index.values
        runner_idx = element_1d[["Node1", "Node2"]].values
        runner_idx = np.unique(runner_idx)
        product_idx = np.unique(edges.values.flatten())

        node_idx_filter_runner = np.intersect1d(coordinates_idx, runner_idx)
        node_idx_filter_product = np.intersect1d(coordinates_idx, product_idx)
        node_idx = np.union1d(node_idx_filter_runner, node_idx_filter_product)

        return node_idx,node_idx_filter_runner,node_idx_filter_product
# %%
