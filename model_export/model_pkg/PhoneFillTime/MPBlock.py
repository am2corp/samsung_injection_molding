from model_pkg.ij_types import Array, Shape
import flax.linen as nn

import jax
import jax.numpy as jnp

class Messenger(nn.Module):
    
    dim: int = 32
    def setup(self):

        self.mlp = nn.Sequential([
            nn.Dense(self.dim),
            nn.silu,
            nn.Dense(self.dim)
        ])

    def __call__(self,
                nodes: Array[float,Shape['n_node, n_node_feat']],
                senders: Array[int,Shape['n_edges']],
                receivers: Array[int,Shape['n_edges']],
                edges: Array[float,Shape['n_edges, n_edge_feat']]=None,
                globals: Array[float,Shape['n_glob_features']]=None):

        n = nodes.shape[0]
        sending_nodes = nodes[senders]


        x = sending_nodes
        if not (edges is None):
            x = jnp.concatenate([sending_nodes,edges],axis=-1)

        if not(globals is None):
            globals = jnp.tile(globals[None],reps=(senders.shape[0],1))
            x = jnp.concatenate([x,globals],axis=1)

        x = self.mlp(x)

        x = jax.ops.segment_sum(x,
                            segment_ids=receivers,
                            num_segments=n)
        
        return x
        

#%%
class MPBlock(nn.Module):

    dim: int = 32
    
    def setup(self):

        self.messenger = Messenger(self.dim)
        self.updater = nn.Sequential([
            nn.Dense(self.dim),
            nn.silu,
            nn.Dense(self.dim)
        ])

    def __call__(self,
                nodes: Array[float,Shape['n_node, n_node_feat']],
                senders: Array[int,Shape['n_edges']],
                receivers: Array[int,Shape['n_edges']],
                edges: Array[float,Shape['n_edges, n_edge_feat']]=None,
                globals: Array[float,Shape['n_glob_features']]=None):

        message = self.messenger(nodes=nodes,
                        edges=edges,
                        senders=senders,
                        receivers=receivers,
                        globals=globals)

        x = jnp.concatenate([nodes,message],axis=1)

        x = self.updater(x)

        return x