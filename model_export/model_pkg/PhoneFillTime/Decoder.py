from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import jax
import jax.numpy as jnp

from . import GConvLayer as GCL

#%%
class Decoder(nn.Module):

    dim: int = 32

    def setup(self):
        
        self.mlp = nn.Sequential([
            nn.Dense(self.dim),
            nn.silu,
            nn.Dense(self.dim),
            nn.silu,
        ])

        self.convolution = GCL.GConvLayer(dim=self.dim)

    def __call__(self,
                grid_features: Array[float,Shape['n_grid, n_feat']],
                node_local_features: Array[float,Shape['n_nodes, n_feat']],
                grid_senders: Array[int,Shape['n2g_edges']],
                grid_receivers: Array[int,Shape['n2g_edges']],
                node_senders: Array[int,Shape['n_edges']],
                node_receivers: Array[int,Shape['n_edges']],
                ) -> Array[float,Shape['n_node, dim']]:

        n_nodes = node_local_features.shape[0]

        node_global_features = jax.ops.segment_sum(data=grid_features[grid_senders],
                                                    segment_ids=grid_receivers,
                                                    num_segments=n_nodes)       

        node_features = jnp.concatenate([node_local_features,node_global_features],axis=1)

        node_features = self.mlp(node_features)

        node_features = self.convolution(nodes=node_features,
                                        senders=node_senders,
                                        receivers=node_receivers,
                                        )


        return node_features