# %%
import typing as tp

import numpy as np
import pandas as pd

from injection_simulation.src.pkg_module_tuple import Array, Shape, DataFrame

import jax

#%5
class FeatLinkerInput(tp.NamedTuple):

    node_type: Array[int,Shape['n_node, runner/linker/product=3']]
    node_raw_idx: Array[int,Shape['n_node']]

    runner_raw_idx: Array[int,Shape['n_runners']]
    product_raw_idx: Array[int,Shape['n_product']]
    product_coordinates: Array[int,Shape['n_product']]

#%%
class FeatLinker(tp.NamedTuple):

    linker_raw_idx: Array[int,Shape['n_linkers']]
    runner_is_linker: Array[float,Shape['n_runner']]
    product_is_linker: Array[float,Shape['n_proudct']]
    product_linker_features: Array[float,Shape['n_product, n_feat=1']]

    linker_run_idx: Array[int,Shape['n_linkers']]
    linker_prod_idx: Array[int,Shape['n_linkers']]

    @classmethod
    def from_array(
        cls,
        node_type: Array[int,Shape['n_node, runner/linker/product=3']],
        node_raw_idx: Array[int,Shape['n_node']],
        runner_raw_idx: Array[float,Shape['n_runners']],
        product_raw_idx: Array[int,Shape['n_product']],
        product_coordinates: Array[float,Shape['n_product, xyz']]
    ) -> "FeatLinker":


        return cls.from_featdata(
                FeatLinkerInput(
                    node_type=node_type,
                    node_raw_idx=node_raw_idx,
                    runner_raw_idx=runner_raw_idx,
                    product_raw_idx=product_raw_idx,
                    product_coordinates=product_coordinates
                )
        )

    @classmethod
    def from_featdata(
        cls, feat_data: FeatLinkerInput
    ) -> "FeatLinker":

        linker_bool = pd.Series(data=feat_data.node_type[:,2],index=feat_data.node_raw_idx).astype(int)
        
        linker_raw_idx = linker_bool[linker_bool==1].index.values

        runner_is_linker = linker_bool.loc[feat_data.runner_raw_idx].values
        product_is_linker = linker_bool.loc[feat_data.product_raw_idx].values
        
        linker_run_idx = np.where(runner_is_linker==1)[0]
        linker_prod_idx = np.where(product_is_linker==1)[0]

        product_linker_features = cls._create_n2l_guassian(coordinates=feat_data.product_coordinates,
                                is_linker=product_is_linker)
        
        return cls(
            linker_raw_idx=linker_raw_idx,
            runner_is_linker=runner_is_linker,
            product_is_linker=product_is_linker,
            product_linker_features=product_linker_features,
            linker_run_idx=linker_run_idx,
            linker_prod_idx=linker_prod_idx
        )

    @classmethod
    def _create_n2l_guassian(cls,
                            coordinates: Array[float,Shape['n_nodes, xyz']],
                            is_linker: Array[int,Shape['n_nodes']]):
        
        linker_coordinates = coordinates[is_linker==1]

        dist_prod2linker = np.linalg.norm(coordinates[:,None] - linker_coordinates[None],axis=-1)
        gauss_prod2linker = np.exp(- dist_prod2linker**2 * 1e4)

        return np.sum(gauss_prod2linker, axis=-1, keepdims=True)