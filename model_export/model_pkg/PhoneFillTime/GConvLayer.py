from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import jax
import jax.numpy as jnp

class GConvLayer(nn.Module):
    
    dim: int = 32
    def setup(self):

        self.weights = nn.Dense(features=self.dim,
                                use_bias=False)
        
        self.bias = self.param('bias',
                            nn.initializers.zeros,
                            (self.dim,))

    def _add_self_loop(self,
                        senders: Array[int,Shape['n_edges']],
                        receivers: Array[int,Shape['n_edges']],
                        n_nodes: int):
        
        self_idx = jnp.arange(n_nodes)

        return jnp.concatenate([senders,self_idx]), jnp.concatenate([receivers,self_idx])

    def _compute_degrees(self,
                        receivers: Array[int,Shape['n_edges']],
                        n_nodes: int 
                        ):
        
        deg = jax.ops.segment_sum(data=jnp.ones_like(receivers),
                            segment_ids=receivers,
                            num_segments=n_nodes)
        
        return deg
        

    def __call__(self,
                nodes: Array[float,Shape['n_node, n_node_feat']],
                senders: Array[int,Shape['n_edges']],
                receivers: Array[int,Shape['n_edges']]
    ) -> Array[float,Shape['n_node, dim']]:

        n_nodes = nodes.shape[0]
        senders,receivers = self._add_self_loop(senders,receivers=receivers,n_nodes=n_nodes)
        degrees = self._compute_degrees(receivers=receivers,n_nodes=n_nodes)

        normalizer = 1 / jnp.sqrt(degrees[senders] * degrees[receivers])
        normalizer = jnp.where(jnp.isinf(normalizer),0,normalizer)
        normalizer = jnp.expand_dims(normalizer,axis=-1)
        
        neighbor_features = self.weights(nodes[senders])
        neighbor_features = neighbor_features * normalizer

        node_features = jax.ops.segment_sum(data=neighbor_features, 
                                        segment_ids=receivers,
                                        num_segments=n_nodes)

        node_features += self.bias
        
        return node_features
        