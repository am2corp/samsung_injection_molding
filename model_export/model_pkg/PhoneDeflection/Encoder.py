from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import jax
import jax.numpy as jnp

from .MPBlock  import MPBlock
from .NodeKCovariance import NodeKCovariance


class NodeEmbedding(nn.Module):

    dim: int = 64

    k_neighbors: int = 20

    def setup(self):

        self.encoder = NodeKCovariance()

        dim_mlp = int(self.dim // 2)

        self.mlp = nn.Sequential(
            [
                nn.Dense(dim_mlp),
                nn.silu,
                nn.Dense(dim_mlp * 2),
                nn.silu,
                nn.Dense(dim_mlp),
                nn.silu,
            ]
        )

        self.mp1 = MPBlock(self.dim)
        self.mp2 = MPBlock(self.dim)

    def __call__(
        self,
        coordinates: Array[float, Shape["n_nodes, xyz"]],
        distance: Array[float, Shape["n_nodes"]],
        senders: Array[int, Shape["n_edges"]],
        receivers: Array[int, Shape["n_edges"]],
    ):

        n_nodes = len(coordinates)

        if distance.ndim == 1:
            distance = jnp.expand_dims(distance, axis=1)

        coordinates_cov = self.encoder(
            coordinates=coordinates,
            senders=senders,
            receivers=receivers,
            k=self.k_neighbors,
        )

        node_features = jnp.concatenate(
            [jnp.reshape(coordinates_cov, (n_nodes, -1)), coordinates, distance],
            axis=-1,
        )

        node_features = self.mlp(node_features)

        node_features = self.mp1(
            nodes=node_features, senders=senders, receivers=receivers
        )

        node_features = self.mp2(
            nodes=node_features, senders=senders, receivers=receivers
        )

        return node_features


# %%
class Encoder(nn.Module):

    dim_hidden: int = 64
    dim_out: int = 32

    k_neighbors: int = 20

    def setup(self):

        self.node_encoder = NodeEmbedding(
            dim=self.dim_hidden,
            k_neighbors=self.k_neighbors,
        )

        self.node_exit = nn.Sequential(
            [
                nn.Dense(self.dim_out),
                nn.silu,
                nn.Dense(self.dim_out),
            ]
        )

        dim_mlp = int(self.dim_hidden // 2)
        self.grid_encoder = nn.Sequential(
            [
                nn.Dense(dim_mlp),
                nn.silu,
                nn.Dense(dim_mlp),
                nn.silu,
                nn.Dense(self.dim_out),
                nn.silu,
            ]
        )

    def __call__(
        self,
        coordinates: Array[float, Shape["n_nodes, xyz"]],
        distance: Array[float, Shape["n_nodes"]],
        senders: Array[int, Shape["n_edges"]],
        receivers: Array[int, Shape["n_edges"]],
        grid_receivers: Array[int, Shape["n2g_edges"]],
        grid_senders: Array[int, Shape["n2g_edges"]],
        grid_density: Array[float, Shape["n_grid"]],
        grid_coordinates: Array[float, Shape["n_grid, xyz"]],
        n_grids: int = None
    ):

        node_features = self.node_encoder(
            coordinates=coordinates,
            distance=distance,
            senders=senders,
            receivers=receivers,
        )

        if n_grids is None:
            n_grids = jnp.max(grid_receivers) + 1

        node_global_features = jax.ops.segment_max(
            data=node_features[grid_senders],
            segment_ids=grid_receivers,
            num_segments=n_grids,
        )

        node_global_features = jnp.nan_to_num(
            node_global_features, neginf=0, posinf=0, nan=0
        )
        node_global_features = self.node_exit(node_global_features)

        if grid_density.ndim == 1:
            grid_density = jnp.expand_dims(grid_density, axis=-1)

        normalizer = jnp.sum(grid_density)

        grid_density = grid_density / normalizer
        grid_features = self.grid_encoder(
            jnp.concatenate([grid_coordinates, grid_density], axis=-1)
        )

        grid_features = jnp.concatenate([grid_features, node_global_features], axis=-1)

        return node_features, grid_features
