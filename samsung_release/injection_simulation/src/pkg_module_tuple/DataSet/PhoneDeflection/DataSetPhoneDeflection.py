# %%
import typing as tp

import re
import numpy as np
import pandas as pd

import jax

from injection_simulation.src.ij_types import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.RawData.PhoneDeflection.RawDataForPhoneDeflection import (
    RawDataForPhoneDeflection,
)

from injection_simulation.src.pkg_module_tuple.Features.PhoneDeflection import (
    FeatPhoneFaces,
    FeatZMax
)
from injection_simulation.src.pkg_module_tuple.Features.PhoneDeflection import FeatElementStiffness
from injection_simulation.src.pkg_module_tuple.Features.PhoneDeflection import FeatGraph

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import FeatProperties, FeatProductGrid

from scipy.spatial import KDTree

K_NEIGHBORS=20

# %%
class DataSetPhoneDeflection(tp.NamedTuple):

    # 1. Node features
    node_coordinates: Array[float, Shape["n_node, xyz"]]
    node_type: Array[int, Shape["n_node, IsSurface/IsInternal/IsSurfaceHorizontal/IsSurfaceVertical"]]
    node_distance: Array[float,Shape['n_nodes']]
    node_zmax:Array[float,Shape['n_nodes']]

    node_raw_idx:Array[int,Shape['n_nodes']]

    # 2. Node senders/receivers
    senders: Array[int,Shape['n_edges']]
    receivers: Array[int,Shape['n_edges']]

    # 3. Product-Grid Nodes data
    grid_coordinates: Array[float,Shape['n_grid, xyz']]
    grid_density: Array[int,Shape['n_grid']]
    product_id_senders: Array[int,Shape['n_p2g_edge']]
    grid_id_receivers: Array[int,Shape['n_p2g_edge']]

    # 4. Injection setting
    properties: Array[float, Shape["1, n_prop"]]
    packing_pressure: float

    # Target
    node_deflection: Array[float, Shape["n_node, xyz"]] = None

    # Optional
    node_stiffness: Array[float,Shape['n_nodes, 9']] = None
    runner_coordinates: Array[float, Shape["n_runner, xyz"]] = None

    # [PATCH fix_y_direction_deflection] (X, Y) rotation applied by the preprocessing: [x, y]_processed = xy_transform @ [x, y]_original
    # Used to bring predicted deflections back to the original axes (see PhoneDeflectionPredictor.predict_to_df)
    xy_transform: Array[float, Shape["2, 2"]] = None

    @classmethod
    def from_sample_dir(cls, sample_dir: str,
                        load_deflection:bool=True) -> "DataSetPhoneDeflection":

        deflection_csv = f"{sample_dir}/deflection.csv" if load_deflection else None

        raw_data = RawDataForPhoneDeflection.from_files(
            coordinates_csv=f"{sample_dir}/coordinates.csv",
            edges_csv=f"{sample_dir}/edges.csv",
            element_1d_udm=f"{sample_dir}/udm.udm",
            properties_csv=f"{sample_dir}/property.csv",
            pack_holding_csv=f"{sample_dir}/pack_holding_control.csv",
            deflection_csv=deflection_csv,
        )

        return cls.from_rawdata(raw_data=raw_data)

    @classmethod
    def from_rawdata(
        cls, raw_data: RawDataForPhoneDeflection
    ) -> "DataSetPhoneDeflection":

        # Node types categorizing
        feat_faces = FeatPhoneFaces.from_rawdata(raw_data=raw_data)

        feat_zmax = FeatZMax.from_featdata(feat_data=feat_faces)

        # Element-Stiffness applied per nodes
        ## Because of heavy computation, it is not used for now
        # feat_stiffness = FeatElementStiffness.from_feat(feat_data=feat_faces)

        feat_graph = FeatGraph.from_array(
            # product_elements=feat_stiffness.product_elements,
            product_elements=feat_faces.product_elements,
            product_coordinates=feat_faces.product_coordinates,
            product_is_linker=feat_faces.product_is_linker,
        )

        # Properties
        feat_prop = FeatProperties.from_rawdata(raw_data=raw_data)
        packing_pressure = float(re.sub(
            r'\D', '', raw_data.pack_holding["Pressure"][0]
        ))

        properties = np.insert(feat_prop.properties,(0),values=packing_pressure*1e-2,axis=1)

        # Create Grid
        feat_grid = FeatProductGrid.from_product_coordinates(product_coordinates=feat_faces.product_coordinates)

        # Target data
        deflection = None
        if not raw_data.deflection is None:
            deflection = raw_data.deflection.loc[feat_faces.product_raw_idx].values

        return cls(
            node_coordinates=feat_faces.product_coordinates,
            node_type=feat_faces.product_node_type,
            # node_stiffness=feat_stiffness.product_node_stiffness_statistics,
            node_distance=feat_graph.product_distance,
            node_zmax=feat_zmax.node_zmax,
            node_raw_idx=feat_faces.product_raw_idx,

            senders=feat_graph.product_senders,
            receivers=feat_graph.product_receivers,

            grid_coordinates=feat_grid.grid_coordinates,
            grid_density=feat_grid.grid_density.astype(float),
            product_id_senders=feat_grid.product_idx,
            grid_id_receivers=feat_grid.grid_idx,

            properties=properties,
            packing_pressure=packing_pressure,

            node_deflection=deflection,

            # [PATCH fix_y_direction_deflection]
            xy_transform=getattr(raw_data, 'xy_transform', None),
        )

    def subsample_product_nodes(
        self,
        n_prodcut_nodes: int = 50_000,
        k_nn_edges: int = K_NEIGHBORS,
    ) -> "DataSetPhoneDeflection":

        coordinates = self.node_coordinates

        n_nodes = len(coordinates)
        idx_sub = np.random.choice(a=n_nodes, size=n_prodcut_nodes, replace=False)
        idx_sub = np.sort(idx_sub)

        sub_coord = coordinates[idx_sub]
        sub_senders, sub_receivers = self._subsample_node_edges(sub_coord=sub_coord,
                                                        k_nn_edges=k_nn_edges)
        
        sub_product_id, sub_grid_id = self._subsample_grid_edges(product_id_senders=self.product_id_senders,
                                                                grid_id_receivers=self.grid_id_receivers,
                                                                idx_sub=idx_sub,)

        node_data_to_replace = dict()        
        for name,value in self._asdict().items():
            if name.startswith('node_') and isinstance(value,(jax.Array,np.ndarray)):
                node_data_to_replace[name] = value[idx_sub]

        node_data_to_replace['senders'] = sub_senders
        node_data_to_replace['receivers'] = sub_receivers
        node_data_to_replace['product_id_senders'] = sub_product_id
        node_data_to_replace['grid_id_receivers'] = sub_grid_id

        return self._replace(
            **node_data_to_replace
        )

    def _subsample_node_edges(self,
                        sub_coord: Array[float,Shape['n_sample, xyz']],
                        k_nn_edges: int = K_NEIGHBORS,
                        ) -> tp.Tuple[Array[int,Shape['n_edge']],
                                        Array[int,Shape['n_edge']]]:
        """
            Sub sampling nodes and create a kNN Graph.
            Element-based edges are not used anymore when subsampled.
        """
        # Create kNN Graph
        kd_prod = KDTree(data=sub_coord)
        _ , knearest = kd_prod.query(x=sub_coord,k=k_nn_edges+1)
        sub_product_receivers = np.repeat(knearest[:,0],repeats=k_nn_edges)
        sub_product_senders = knearest[:,1:].flatten()

        return sub_product_senders, sub_product_receivers

    def _subsample_grid_edges(self,
                            product_id_senders:Array[int,Shape['n_grid_edges']],
                            grid_id_receivers:Array[int,Shape['n_grid_edges']],
                            idx_sub: Array[int,Shape['n_sample,']]
                            ) -> tp.Tuple[Array[int,Shape['n_grid_edges']],
                                        Array[int,Shape['n_grid_edges']]]:
        
        _prod_senders_select = np.isin(product_id_senders,idx_sub)
        prod_id_senders_select_sub = product_id_senders[_prod_senders_select]
        sub_product_id_senders= np.searchsorted(prod_id_senders_select_sub,idx_sub)
        sub_grid_id_receivers = grid_id_receivers[_prod_senders_select]

        return sub_product_id_senders, sub_grid_id_receivers

    def __str__(self) -> str:

        array_str_list = list()
        value_list = list()

        for name, value in self._asdict().items():

            if hasattr(value, "shape"):
                array_str_list.append(f"{name}: {value.shape}")

            else:
                value_list.append(f"{name}: {value}")

        str_list = array_str_list + value_list

        return "\n".join(str_list)

    def __repr__(self):
        return str(self)

# %%
