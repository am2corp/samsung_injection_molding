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
    FeatProductElementSenderReceiver,
    FeatProductKNNSenderReceiver,
    FeatProductDistance,
    FeatProductGrid
)

from injection_simulation.src.pkg_module_tuple.Features.PhoneFillTime import FeatProperties

from scipy.spatial import KDTree

#%%
class DataSetPhoneFillTime(tp.NamedTuple):

    # 1. Runners nodes data
    runner_coordinates: Array[float, Shape["n_runner, xyz"]]
    runner_distance: Array[float,Shape['n_runner']]
    runner_senders: Array[int,Shape['n_runner_edge']]
    runner_receivers: Array[int,Shape['n_runner_edge']]

    #TODO: Add gemeotry freatures for runners
    # runner_features: Array[float,Shape['n_runner, geometry_feature']]
    # runner_edge_features: Array[float,Shape['n_runner_edge, geometry_feature']]
    
    # 2. Product nodes data
    product_coordinates: Array[float,Shape['n_product, xyz']]
    product_distance: Array[float,Shape['n_product']]
    product_senders: Array[int,Shape['n_product_edge']]
    product_receivers: Array[int,Shape['n_product_edge']]

    # 3. Product-Grid Nodes data
    grid_coordinates: Array[float,Shape['n_grid, xyz']]
    grid_density: Array[int,Shape['n_grid']]
    product_id_senders: Array[int,Shape['n_p2g_edge']]
    grid_id_receivers: Array[int,Shape['n_p2g_edge']]

    # 4. Porperty
    properties: Array[float,Shape['1, n_prop']]

    # Target
    runner_filltime: Array[float,Shape['n_runner']]
    product_filltime: Array[float,Shape['n_product']]


    @classmethod
    def from_sample_dir(cls,
                        sample_dir: str) -> 'DataSetPhoneFillTime':

        raw_data = RawDataForPhoneFillTime.from_files(
                    coordinates_csv=f"{sample_dir}/coordinates.csv",
                    edges_csv=f"{sample_dir}/edges.csv",
                    element_1d_udm=f"{sample_dir}/udm.udm",
                    properties_csv=f"{sample_dir}/property.csv",
                    filltime_csv=f"{sample_dir}/filltime.csv"
            )

        return cls.from_rawdata(raw_data=raw_data)       

    @classmethod
    def from_rawdata(cls, raw_data: RawDataForPhoneFillTime) -> 'DataSetPhoneFillTime':

        feat_nodes = FeatNodeCoordinateType.from_rawdata(raw_data=raw_data)

        # Runner node processing
        feat_runners = FeatRunnerDirection.from_rawdata(raw_data=raw_data)
        
        # Product node processing
        feat_element = FeatProductElementSenderReceiver.from_featdata(feat_data=feat_nodes)

        # feat_element = FeatProductKNNSenderReceiver.from_featdata(feat_data=feat_nodes)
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

        # Target data
        runner_filltime = None
        product_filltime = None
        if not raw_data.filltime is None:
            runner_filltime = raw_data.filltime.loc[feat_runners.runner_raw_idx].values
            product_filltime = raw_data.filltime.loc[feat_element.product_raw_idx].values

        return cls(
            # Gathering Runners data
            runner_coordinates = feat_runners.runner_coordinates,
            runner_distance = feat_runners.runner_dist,
            runner_senders = feat_runners.runner_senders,
            runner_receivers = feat_runners.runner_receivers,

            # Gathering Product data,
            product_senders = feat_element.product_senders,
            product_receivers = feat_element.product_receivers,
            product_coordinates = feat_element.product_coordinates,
            product_distance = feat_distance.product_dist,

            # Grid features,
            grid_coordinates = feat_grid.grid_coordinates,
            grid_density = feat_grid.grid_density,
            product_id_senders = feat_grid.product_idx,
            grid_id_receivers = feat_grid.grid_idx,

            # Properties
            properties = feat_prop.properties,

            # Target
            runner_filltime=runner_filltime,
            product_filltime=product_filltime
            )
    
    def subsample_product_nodes(self,
                    n_prodcut_nodes: int = 50_000,
                    k_nn_edges: int = 20,
                    ) -> 'DataSetPhoneFillTime':
        
        coordinates = self.product_coordinates
        distance = self.product_distance

        n_nodes = len(coordinates)
        idx_sub = np.random.choice(a=n_nodes,size=n_prodcut_nodes,replace=False)
        idx_sub = np.sort(idx_sub)

        sub_coord = coordinates[idx_sub]
        sub_dist = distance[idx_sub]

        if not self.product_filltime is None:
            sub_filltime = self.product_filltime[idx_sub]

        # Create kNN Graph
        kd_prod = KDTree(data=sub_coord)
        _ , knearest = kd_prod.query(x=sub_coord,k=k_nn_edges+1)
        sub_product_receivers = np.repeat(knearest[:,0],repeats=k_nn_edges)
        sub_product_senders = knearest[:,1:].flatten()

        # Connect Product to the Grid
        ## Node -> Grid should be a single and unique link
        
        _prod_senders_select = np.isin(self.product_id_senders,idx_sub)
        prod_id_senders_select_sub = self.product_id_senders[_prod_senders_select]
        sub_product_id_senders= np.searchsorted(prod_id_senders_select_sub,idx_sub)
        sub_grid_id_receivers = self.grid_id_receivers[_prod_senders_select]

        return type(self)(
            # Same Runners data
            runner_coordinates = self.runner_coordinates,
            runner_distance = self.runner_distance,
            runner_senders = self.runner_senders,
            runner_receivers = self.runner_receivers,
            
            # Gathering Product data,
            product_senders = sub_product_senders,
            product_receivers = sub_product_receivers,
            product_coordinates = sub_coord,
            product_distance = sub_dist,

            # Grid features,
            grid_coordinates = self.grid_coordinates,
            grid_density = self.grid_density,
            product_id_senders = sub_product_id_senders,
            grid_id_receivers = sub_grid_id_receivers,

            # Properties
            properties = self.properties,

            # Target
            runner_filltime=self.runner_filltime,
            product_filltime=sub_filltime
        )

    def __str__(self) -> str:
        str_list = [f"{name}: {getattr(self,name).shape}" for name in self._fields]
        return "\n".join(str_list)

    def __repr__(self):
        return str(self)