from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import jax
import jax.numpy as jnp

from . import Encoder as ENC
from . import AttentionBlock as AB
from . import Decoder as DC

#%%
class GridModel(nn.Module):

    n_att_block: int=2
    k_neighbors: int=20

    encoder_dim: int = 64
    process_dim: int = 128

    def setup(self):

        self.encoder = ENC.Encoder(dim_out=self.process_dim,
                                k_neighbors=self.k_neighbors,
                                dim=self.encoder_dim)
        
        self.properties_encoder = nn.Sequential([
            nn.Dense(self.process_dim),
            nn.silu,
            nn.Dense(self.process_dim*2)
        ])

        self.attentions = [AB.LinearAttention(features=self.process_dim) for _ in range(self.n_att_block)]

        self.decoder = DC.Decoder(dim=self.encoder_dim)

    def __call__(self, 
                coordinates: Array[float, Shape["n_nodes, xyz"]],
                distance: Array[float, Shape["n_nodes"]],
                senders: Array[int, Shape["n_edges"]],
                receivers: Array[int, Shape["n_edges"]],
                n2g_receivers: Array[int, Shape["n2g_edges"]],
                n2g_senders: Array[int,Shape['n2g_edges']],
                n_grids:int,
                grid_density: Array[float,Shape['n_grid']],
                grid_coordinates:Array[float,Shape['n_grid, xyz']],
                product_linker_features:Array[int,Shape['n_nodes, n_feat']],
                linker_encoded: Array[float,Shape['n_nodes, dim']]=None,
                properties: Array[float,Shape['1, n_prop']]=None
                ) -> Array[float,Shape['n_nodes, encoder_dim']]:
        
        node_features, grid_features = self.encoder(coordinates=coordinates,
                                                    distance=distance,
                                                    senders=senders,
                                                    receivers=receivers,
                                                    grid_receivers=n2g_receivers,
                                                    grid_senders=n2g_senders,
                                                    n_grids=n_grids,
                                                    grid_coordinates=grid_coordinates,
                                                    grid_density=grid_density,
                                                    product_linker_features=product_linker_features,
                                                    linker_encoded=linker_encoded)
        
        if not properties is None:
            grid_features = grid_features + self.properties_encoder(properties)

        grid_features = jnp.expand_dims(grid_features,0)

        for att_block in self.attentions:
            grid_features = att_block(grid_features) # (1, n_grid, features)

        grid_features = grid_features[0]

        node_decoded = self.decoder(grid_features=grid_features,
                                    node_local_features=node_features,
                                    grid_senders=n2g_receivers,
                                    grid_receivers=n2g_senders,
                                    node_senders=senders,
                                    node_receivers=receivers
                                    )
        
        return node_decoded