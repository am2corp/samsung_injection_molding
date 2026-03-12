from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import jax
import jax.numpy as jnp

from . import MPBlock as MPB
from .NodeKCovariance import NodeKCovariance

class NodeEmbedding(nn.Module):

    dim: int = 64
    k_neighbors: int = 20
    
    def setup(self):

        self.encoder = NodeKCovariance()

        self.node_project = nn.Dense(self.dim)

        self.mlp = nn.Sequential(
            [
                nn.Dense(self.dim*2),
                nn.silu,
                nn.Dense(self.dim),
                nn.silu,
            ]
        )

        self.mp1 = MPB.MPBlock(self.dim)
        self.mp2 = MPB.MPBlock(self.dim)

    def __call__(
        self,
        coordinates: Array[float, Shape["n_nodes, xyz"]],
        distance: Array[float, Shape["n_nodes"]],
        product_linker_features: Array[float,Shape['n_nodes, n_feat']],
        senders: Array[int, Shape["n_edges"]],
        receivers: Array[int, Shape["n_edges"]],
        linker_encoded: Array[float,Shape['n_nodes, dim']] = None,
    ):

        n_nodes = coordinates.shape[0]

        if distance.ndim == 1:
            distance = jnp.expand_dims(distance, axis=1)

        coordinates_cov = self.encoder(
            coordinates=coordinates, senders=senders, receivers=receivers, k=self.k_neighbors
        )

        node_features = jnp.concatenate(
            [jnp.reshape(coordinates_cov, (n_nodes, -1)), coordinates, distance, product_linker_features],
            axis=-1,
        )

        node_features = self.node_project(node_features)

        if not linker_encoded is None:
            node_features = jnp.concatenate([node_features,linker_encoded],axis=-1)

        node_features = self.mlp(node_features)

        node_features = self.mp1(
            nodes=node_features, senders=senders, receivers=receivers
        )

        node_features = self.mp2(
            nodes=node_features, senders=senders, receivers=receivers
        )

        return node_features
    
#%%
class Encoder(nn.Module):

    dim: int = 64
    dim_out: int = 32
    k_neighbors: int = 20

    def setup(self):

        self.node_encoder = NodeEmbedding(dim=self.dim,
                                        k_neighbors=self.k_neighbors)

        self.node_exit = nn.Sequential([
            nn.Dense(self.dim_out),
            nn.silu,
            nn.Dense(self.dim_out)
        ])

        self.grid_encoder = nn.Sequential([
            nn.Dense(self.dim),
            nn.silu,
            nn.Dense(self.dim),
            nn.silu,
            nn.Dense(self.dim_out),
            nn.silu
        ])
    
    def __call__(self,
                coordinates: Array[float, Shape["n_nodes, xyz"]],
                distance: Array[float, Shape["n_nodes"]],
                senders: Array[int, Shape["n_edges"]],
                receivers: Array[int, Shape["n_edges"]],
                grid_receivers: Array[int, Shape["n2g_edges"]],
                grid_senders: Array[int,Shape['n2g_edges']],
                n_grids:int,
                grid_density: Array[float,Shape['n_grid']],
                grid_coordinates:Array[float,Shape['n_grid, xyz']],
                product_linker_features: Array[float,Shape['n_product, n_feat']],
                linker_encoded: Array[float,Shape['n_nodes, dim']] = None,
                ):
        
        node_features = self.node_encoder(coordinates=coordinates,
                                        distance=distance,
                                        senders=senders,
                                        receivers=receivers,
                                        product_linker_features=product_linker_features,
                                        linker_encoded=linker_encoded)

        node_global_features = jax.ops.segment_max(data=node_features[grid_senders],
                                            segment_ids=grid_receivers,
                                            num_segments=n_grids)
        node_global_features = jnp.nan_to_num(node_global_features,neginf=0,posinf=0,nan=0)
        
        node_global_features = self.node_exit(node_global_features)

        if grid_density.ndim ==1 :
            grid_density = jnp.expand_dims(grid_density,axis=-1)

        normalizer = jnp.sum(grid_density)

        grid_density = grid_density / normalizer
        grid_features = self.grid_encoder(jnp.concatenate([grid_coordinates,grid_density],axis=-1))

        grid_features = jnp.concatenate([grid_features,node_global_features],axis=-1)

        return node_features, grid_features