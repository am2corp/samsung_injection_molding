from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import typing as tp

import jax
import jax.numpy as jnp

from . import ProdModel
from . import GNNRecurrent

N_GRID = 1800

# %%
class FullModel(nn.Module):

    # Runner/Product hidden dimension
    encoder_dim: int = 64

    # Product model parameters
    n_att_block: int = 2
    k_neighbors: int = 20
    process_dim: int = 128

    def setup(self):

        self.runner_model_forward = GNNRecurrent.GNNRecurrent(dim=self.encoder_dim,n_loop=5)
        self.runner_model_backward = GNNRecurrent.GNNRecurrent(dim=self.encoder_dim,n_loop=10)

        self.runner_merger = nn.Sequential([
            nn.Dense(self.encoder_dim),
            nn.silu,
            nn.Dense(self.encoder_dim)
        ])

        self.prod_model = ProdModel.GridModel(
            n_att_block=self.n_att_block,
            k_neighbors=self.k_neighbors,
            encoder_dim=self.encoder_dim,
            process_dim=self.process_dim,
        )

        self.decoder = nn.Sequential([
            nn.Dense(self.encoder_dim),
            nn.silu,
            nn.Dense(self.encoder_dim*2) ,
            nn.silu,
            nn.Dense(self.encoder_dim),
            nn.silu,
            nn.Dense(1),
            jnp.square
        ])

    def __call__(
        self,
        runner_dist: Array[float, Shape["n_run, 1"]],
        runner_features: Array[float, Shape["n_runner, input_dim"]],
        runner_edge_features: Array[float, Shape["n_run_edge, input_dim"]],
        runner_senders: Array[int, Shape["n_run_edge"]],
        runner_receivers: Array[int, Shape["n_run_edge"]],
        # runner_sorted_idx: Array[int,Shape['n_run']],
        # runner_parent_map: tp.Dict[int,int],
        # runner_edge_feature_index_map: tp.Dict[tp.Tuple[int,int],int],
        
        linker_run_prod_idx: Array[int, Shape["n_linker, 2"]],

        properties: Array[float, Shape["1, n_prop"]],

        product_linker_features: Array[float, Shape["n_prod, feat_dim"]],
        product_coordinates: Array[float,Shape['n_prod, xyz']],
        product_distance: Array[float,Shape['n_prod, 1']],
        product_senders: Array[int,Shape['n_prod_edge']],
        product_receivers: Array[int,Shape['n_prod_edge']],
        n2g_receivers: Array[int,Shape['n_grid_edge']],
        n2g_senders: Array[int,Shape['n_grid_edge']],

        grid_density: Array[float,Shape['n_grid, 1']],
        grid_coordinates:Array[float,Shape['n_grd, xyz']],
    ) -> tp.Tuple[Array[float,Shape['n_runner,1']],Array[float,Shape['n_product,1']]]:


        if runner_dist.ndim ==1 :
            runner_dist = jnp.expand_dims(runner_dist,axis=-1)

        runner_feat = jnp.concatenate([runner_features, runner_dist], axis=-1)
        
        runner_encoded = self.runner_model_forward(
            node_features=runner_feat,
            edge_features=runner_edge_features,
            senders=runner_senders,
            receivers=runner_receivers,
            # sorted_nodes=runner_sorted_idx,
            # parent_map=runner_parent_map,
            # edge_feature_index_map=runner_edge_feature_index_map,
            properties=properties,
        )  # (n_runner, encoder_dim)

        linker_encoded = jnp.zeros(
            (product_linker_features.shape[0], self.encoder_dim)
        )
        linker_encoded = linker_encoded.at[linker_run_prod_idx[:, 1]].set(
            runner_encoded[linker_run_prod_idx[:, 0]]
        )

        prod_encoded = self.prod_model(
            coordinates=product_coordinates,
            distance=product_distance,
            senders=product_senders,
            receivers=product_receivers,
            n2g_receivers=n2g_receivers,
            n2g_senders=n2g_senders,
            n_grids=N_GRID,
            grid_density=grid_density,
            grid_coordinates=grid_coordinates,
            product_linker_features=product_linker_features,
            linker_encoded=linker_encoded,
            properties=properties
        ) # (n_prod, encoder_dim)

        # Backward product -> runner
        linker_backward = jnp.zeros((runner_encoded.shape[0], self.encoder_dim))
        linker_backward = linker_backward.at[linker_run_prod_idx[:,0]].set(prod_encoded[linker_run_prod_idx[:,1]])
        runner_backward = self.runner_model_backward(node_features=linker_backward,
                                                    edge_features=runner_edge_features,
                                                    senders=runner_receivers,
                                                    receivers=runner_senders,
                                                    properties=properties)

        runner_merged = jnp.concatenate([runner_encoded,runner_backward],axis=1)
        runner_merged = self.runner_merger(runner_merged)

        # Prediction phase
        prod_predict = self.decoder(prod_encoded)
        runner_predict = self.decoder(runner_merged)

        return runner_predict, prod_predict
