from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import jax
import jax.numpy as jnp

from . import Encoder as ENC
from . import AttentionBlock as AB
from . import GConvLayer as GCL

#%%
NX = 20
NY = 30
NZ = 3

N_GRID = NX * NY * NZ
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
        self.projection = nn.Dense(3,use_bias=False)

    def __call__(self,
                grid_features: Array[float,Shape['n_grid, n_feat']],
                node_local_features: Array[float,Shape['n_nodes, n_feat']],
                grid_senders: Array[int,Shape['n2g_edges']],
                grid_receivers: Array[int,Shape['n2g_edges']],
                node_senders: Array[int,Shape['n_edges']],
                node_receivers: Array[int,Shape['n_edges']],
                ):

        n_nodes = len(node_local_features)

        node_global_features = jax.ops.segment_sum(data=grid_features[grid_senders],
                                                    segment_ids=grid_receivers,
                                                    num_segments=n_nodes)       

        node_features = jnp.concatenate([node_local_features,node_global_features],axis=1)

        node_features = self.mlp(node_features)

        node_features = self.convolution(nodes=node_features,
                                        senders=node_senders,
                                        receivers=node_receivers,
                                        )

        out = self.projection(node_features)

        return out

#%%

class Model(nn.Module):

    n_att_block: int=2
    k_neighbors: int=20

    dim_hidden: int=64
    dim_encoder: int=32

    def setup(self):

        self.encoder = ENC.Encoder(dim_hidden=self.dim_hidden,
                                    dim_out=self.dim_encoder,
                                    k_neighbors=self.k_neighbors)
        
        self.properties_projection = nn.Sequential([
            nn.Dense(self.dim_encoder),
            nn.silu,
            nn.Dense(self.dim_encoder*2)
        ])
        self.properties_skip_connect = nn.Sequential([
            nn.Dense(self.dim_encoder),
            nn.silu,
        ])

        self.attentions = [AB.LinearAttention(features=self.dim_encoder) for _ in range(self.n_att_block)]

        self.decoder = Decoder(dim=self.dim_encoder)

    def __call__(self, 
                coordinates: Array[float, Shape["n_nodes, xyz"]],
                distance: Array[float, Shape["n_nodes"]],
                senders: Array[int, Shape["n_edges"]],
                receivers: Array[int, Shape["n_edges"]],
                n2g_receivers: Array[int, Shape["n2g_edges"]],
                n2g_senders: Array[int,Shape['n2g_edges']],
                grid_density: Array[float,Shape['n_grid']],
                grid_coordinates:Array[float,Shape['n_grid, xyz']],
                properties: Array[float,Shape['1, n_prop']]):
        
        
        properties = self.properties_projection(properties)

        n_grids = len(grid_coordinates)
        node_features, grid_features = self.encoder(coordinates=coordinates,
                                                    distance=distance,
                                                    senders=senders,
                                                    receivers=receivers,
                                                    grid_receivers=n2g_receivers,
                                                    grid_senders=n2g_senders,
                                                    grid_coordinates=grid_coordinates,
                                                    n_grids=n_grids,
                                                    grid_density=grid_density)
    
        grid_features = grid_features + properties

        grid_features = jnp.expand_dims(grid_features,0)
        for att_block in self.attentions:
            grid_features = att_block(grid_features) # (1, n_grid, features)
        grid_features = grid_features[0]

        grid_features = grid_features + self.properties_skip_connect(properties)

        node_decoded = self.decoder(grid_features=grid_features,
                                    node_local_features=node_features,
                                    grid_senders=n2g_receivers,
                                    grid_receivers=n2g_senders,
                                    node_senders=senders,
                                    node_receivers=receivers
                                    )
        
        return node_decoded