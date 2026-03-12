#%%
import flax.linen as nn

import jax
import jax.numpy as jnp

import typing as tp
from model_pkg.ij_types import Array, Shape

#%%
from .MPBlock import MPBlock

#%%
class GNNRecurrent(nn.Module):

    dim: int = 64
    n_loop: int = 5
    
    def setup(self):

        self.node_embedding = nn.Dense(self.dim)       
        self.edge_embedding = nn.Dense(self.dim)
        self.prop_embedding = nn.Dense(self.dim)

        self.message_passing = MPBlock(dim=self.dim)

    def __call__(self,
                node_features: Array[float,Shape['n_runner, dim']],
                edge_features: Array[float,Shape['n_runner_edge, dim']],
                properties: Array[float, Shape['1, n_prop']],
                senders: Array[int, Shape['n_runner_edge']],
                receivers:Array[int,Shape['n_runner_edge']]
                ) -> Array[float,Shape['n_runner, dim']]:
    

        x = self.node_embedding(node_features)
        edge_features = self.edge_embedding(edge_features)
        properties = self.prop_embedding(properties)

        if properties.ndim > 1:
            properties = properties.flatten()

        for _ in range(self.n_loop - 1):

            x = self.message_passing(nodes=x,
                                senders=senders,
                                receivers=receivers,
                                edges=edge_features,
                                globals=properties)

        x = jax.lax.stop_gradient(x)

        x = self.message_passing(nodes=x,
                                senders=senders,
                                receivers=receivers,
                                edges=edge_features,
                                globals=properties)

        return x

