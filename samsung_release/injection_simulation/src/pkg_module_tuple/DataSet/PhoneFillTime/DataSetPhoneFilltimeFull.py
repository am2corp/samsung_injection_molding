#%%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.ij_types import Array, Shape, DataFrame

from injection_simulation.src.pkg_module_tuple.RawData import RawDataForPhoneFillTime

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import (
    FeatNodeCoordinateType)

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import (
    FeatRunnerDirection)

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import (
    FeatRunnerGeometry,
    FeatRunnerNodeEdgeGeometry
)
from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import (
    FeatProductElementSenderReceiver,
    FeatProductKNNSenderReceiver,
    FeatProductDistance,
    FeatProductGrid
)

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import FeatProperties

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import FeatLinker

from scipy.spatial import KDTree

#%%
class DataSetPhoneFillTimeFull(tp.NamedTuple):

    # 1. Runners nodes data
    runner_coordinates: Array[float, Shape["n_runner, xyz"]]
    runner_distance: Array[float,Shape['n_runner']]
    runner_senders: Array[int,Shape['n_runner_edge']]
    runner_receivers: Array[int,Shape['n_runner_edge']]
    runner_linker_features: Array[float,Shape['n_runner']]

    runner_features: Array[float,Shape['n_runner, geometry_feature']]
    runner_edge_features: Array[float,Shape['n_runner_edge, geometry_feature']]

    runner_raw_idx: Array[int,Shape['n_runner']]

    # 2. Product nodes data
    product_coordinates: Array[float,Shape['n_product, xyz']]
    product_distance: Array[float,Shape['n_product']]
    product_senders: Array[int,Shape['n_product_edge']]
    product_receivers: Array[int,Shape['n_product_edge']]
    product_linker_features: Array[float,Shape['n_product']]

    product_raw_idx: Array[int,Shape['n_product']]

    # 3. Product-Grid Nodes data
    grid_coordinates: Array[float,Shape['n_grid, xyz']]
    grid_density: Array[int,Shape['n_grid']]
    product_id_senders: Array[int,Shape['n_p2g_edge']]
    grid_id_receivers: Array[int,Shape['n_p2g_edge']]

    # 4. Porperty
    properties: Array[float,Shape['1, n_prop']]

    # 5. Linker correspondances
    linker_run_prod_idx: Array[int,Shape['n_linkers,2']]

    # Target
    runner_filltime: Array[float,Shape['n_runner']]
    product_filltime: Array[float,Shape['n_product']]
    linker_filltime: Array[float,Shape['n_linker']]

    @classmethod
    def from_sample_dir(cls,
                        sample_dir: str,
                        load_filltime:bool=True,
                        load_gates:bool=True) -> 'DataSetPhoneFillTimeFull':

        filltime_csv = f"{sample_dir}/filltime.csv" if load_filltime else None
        gates_csv = f"{sample_dir}/gates.csv" if load_gates else None
        raw_data = RawDataForPhoneFillTime.from_files(
                    coordinates_csv=f"{sample_dir}/coordinates.csv",
                    edges_csv=f"{sample_dir}/edges.csv",
                    element_1d_udm=f"{sample_dir}/udm.udm",
                    properties_csv=f"{sample_dir}/property.csv",
                    gates_csv=gates_csv,
                    filltime_csv=filltime_csv
            )

        return cls.from_rawdata(raw_data=raw_data)       

    @classmethod
    def from_rawdata(cls, raw_data: RawDataForPhoneFillTime) -> 'DataSetPhoneFillTimeFull':

        feat_nodes = FeatNodeCoordinateType.from_rawdata(raw_data=raw_data)

        # Runner node processing
        feat_runners = FeatRunnerDirection.from_rawdata(raw_data=raw_data)

        feat_runners_geom = FeatRunnerGeometry.from_rawdata(raw_data=raw_data)
        feat_runners_graph= FeatRunnerNodeEdgeGeometry.from_array(
            element_1d_geometry=feat_runners_geom.element_1d_geometry,
            runner_raw_idx=feat_runners.runner_raw_idx,
            runner_senders=feat_runners.runner_senders,
            runner_receivers=feat_runners.runner_receivers,
            runner_edge_dist=feat_runners.runner_edge_dist
        )

        # Product node processing
        feat_element = FeatProductElementSenderReceiver.from_featdata(feat_data=feat_nodes)
        feat_distance = FeatProductDistance.from_array(
            product_senders=feat_element.product_senders,
            product_receivers=feat_element.product_receivers,
            product_edge_dist=feat_element.product_edge_dist,
            product_raw_idx=feat_element.product_raw_idx,
            runner_dist=feat_runners.runner_dist,
            runner_raw_idx=feat_runners.runner_raw_idx
            )
        
        # Grid features processing
        feat_grid = FeatProductGrid.from_featdata(feat_data=feat_nodes)

        # properties scaling
        feat_prop = FeatProperties.from_rawdata(raw_data=raw_data)

        # Linkers
        feat_linker = FeatLinker.from_array(node_type=feat_nodes.node_type,
                                            node_raw_idx=feat_nodes.node_raw_idx,
                                            runner_raw_idx=feat_runners.runner_raw_idx,
                                            product_raw_idx=feat_element.product_raw_idx,
                                            product_coordinates=feat_element.product_coordinates)
        product_linker_features = np.concatenate([feat_linker.product_is_linker[:,None],feat_linker.product_linker_features],axis=-1)

        linker_run_prod_idx = np.stack([feat_linker.linker_run_idx,feat_linker.linker_prod_idx],axis=-1)

        # Target data
        runner_filltime = None
        product_filltime = None
        linker_filltime = None
        if not raw_data.filltime is None:
            runner_filltime = raw_data.filltime.loc[feat_runners.runner_raw_idx].values
            product_filltime = raw_data.filltime.loc[feat_element.product_raw_idx].values
            linker_filltime = raw_data.filltime.loc[feat_linker.linker_raw_idx].values

        return cls(
            # Gathering Runners data
            runner_coordinates = feat_runners.runner_coordinates,
            runner_distance = feat_runners.runner_dist,
            runner_senders = feat_runners.runner_senders,
            runner_receivers = feat_runners.runner_receivers,
            runner_linker_features = feat_linker.runner_is_linker,
            runner_features = feat_runners_graph.node_features,
            runner_edge_features = feat_runners_graph.edge_features,
            runner_raw_idx = feat_runners.runner_raw_idx,

            # Gathering Product data,
            product_senders = feat_element.product_senders,
            product_receivers = feat_element.product_receivers,
            product_coordinates = feat_element.product_coordinates,
            product_distance = feat_distance.product_dist,
            product_linker_features = product_linker_features,
            product_raw_idx = feat_element.product_raw_idx,

            # Grid features,
            grid_coordinates = feat_grid.grid_coordinates,
            grid_density = feat_grid.grid_density.astype(float),
            product_id_senders = feat_grid.product_idx,
            grid_id_receivers = feat_grid.grid_idx,

            # Linker idx
            linker_run_prod_idx = linker_run_prod_idx,

            # Properties
            properties = feat_prop.properties,

            # Target
            runner_filltime=runner_filltime,
            product_filltime=product_filltime,
            linker_filltime=linker_filltime
            )
    
    def subsample_product_nodes(self,
                    n_prodcut_nodes: int = 50_000,
                    k_nn_edges: int = 20,
                    ) -> 'DataSetPhoneFillTimeFull':
        
        coordinates = self.product_coordinates
        distance = self.product_distance
        product_linker_features = self.product_linker_features
        product_id = self.product_raw_idx

        # idx_linker = np.where(product_linker_features[:,0]==1)[0]
        idx_linker = self.linker_run_prod_idx[:,1]
        n_linker = len(idx_linker)

        n_nodes = len(coordinates)
        idx_sub = np.random.choice(a=np.setdiff1d(np.arange(n_nodes),idx_linker),size=n_prodcut_nodes - len(idx_linker),replace=False)
        idx_sub = np.sort(idx_sub)
        idx_sub = np.concatenate([idx_linker,idx_sub]) # The first products represent the linkers
        # _idx_sub_sorter = np.argsort(idx_sub)
        # idx_sub = idx_sub[_idx_sub_sorter]

        # Update linker
        linker_prod_idx = np.arange(n_linker)
        linker_run_prod_idx = np.stack([self.linker_run_prod_idx[:,0],linker_prod_idx],axis=-1)

        # Update product-node data
        sub_product_idx = product_id[idx_sub]
        sub_coord = coordinates[idx_sub]
        sub_dist = distance[idx_sub]
        sub_linker_features = product_linker_features[idx_sub]

        sub_filltime=None
        if not self.product_filltime is None:
            sub_filltime = self.product_filltime[idx_sub]

        # Create kNN Graph
        kd_prod = KDTree(data=sub_coord)
        _ , knearest = kd_prod.query(x=sub_coord,k=k_nn_edges+1)
        sub_product_receivers = np.repeat(knearest[:,0],repeats=k_nn_edges)
        sub_product_senders = knearest[:,1:].flatten()

        # Connect Product to the Grid
        ## Node -> Grid should be a single and unique link
        
        # [PATCH fix_grid_mapping] idx_sub is NOT sorted (linkers first): link local node k <-> grid of idx_sub[k].
        # Previous (wrong) logic, kept for reference:
        # _prod_senders_select = np.isin(self.product_id_senders,idx_sub)
        # prod_id_senders_select_sub = self.product_id_senders[_prod_senders_select]
        # sub_product_id_senders= np.searchsorted(prod_id_senders_select_sub,idx_sub)
        # sub_grid_id_receivers = self.grid_id_receivers[_prod_senders_select]
        _sorter = np.argsort(self.product_id_senders)
        _pos = _sorter[np.searchsorted(self.product_id_senders, idx_sub, sorter=_sorter)]
        assert np.array_equal(self.product_id_senders[_pos], idx_sub), "Each product node must have exactly one grid link"
        sub_product_id_senders = np.arange(len(idx_sub))
        sub_grid_id_receivers = self.grid_id_receivers[_pos]

        ## FIX (disabled): the logic above assumes idx_sub is sorted, but linkers are put first,
        ## so product->grid links get scrambled depending on node numbering.
        ## The version below maps local node k <-> grid of idx_sub[k], independent of numbering.
        # _sorter = np.argsort(self.product_id_senders)
        # _pos = _sorter[np.searchsorted(self.product_id_senders, idx_sub, sorter=_sorter)]
        # assert np.array_equal(self.product_id_senders[_pos], idx_sub), "Each product node must have exactly one grid link"
        # sub_product_id_senders = np.arange(len(idx_sub))
        # sub_grid_id_receivers = self.grid_id_receivers[_pos]

        return type(self)(
            # Same Runners data
            runner_coordinates = self.runner_coordinates,
            runner_distance = self.runner_distance,
            runner_senders = self.runner_senders,
            runner_receivers = self.runner_receivers,
            runner_linker_features = self.runner_linker_features,
            runner_features = self.runner_features,
            runner_edge_features = self.runner_edge_features,
            runner_raw_idx = self.runner_raw_idx,
            
            # Gathering Product data,
            product_senders = sub_product_senders,
            product_receivers = sub_product_receivers,
            product_coordinates = sub_coord,
            product_distance = sub_dist,
            product_linker_features = sub_linker_features,
            product_raw_idx=sub_product_idx,

            # Grid features,
            grid_coordinates = self.grid_coordinates,
            grid_density = self.grid_density.astype(float),
            product_id_senders = sub_product_id_senders,
            grid_id_receivers = sub_grid_id_receivers,

            # Linker idx
            linker_run_prod_idx = linker_run_prod_idx,

            # Properties
            properties = self.properties,

            # Target
            runner_filltime=self.runner_filltime,
            product_filltime=sub_filltime,
            linker_filltime=self.linker_filltime,
        )

    def __str__(self) -> str:
        str_list = list()

        for name in self._fields:
            value = getattr(self,name)
            if isinstance(value,np.ndarray):
                str_list.append(f"{name}: {getattr(self,name).shape}")

        return "\n".join(str_list)

    def __repr__(self):
        return str(self)