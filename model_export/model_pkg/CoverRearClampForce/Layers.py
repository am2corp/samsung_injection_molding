# %%
import jax
import flax.linen as nn
import jax.numpy as jnp

import typing as tp

from model_pkg.ij_types import Array, Shape

# %%
class NodeEmbedding(nn.Module):

    def __call__(
        self,
        node_thickness: Array[float, Shape["n_nodes, 1"]],
        node_gate_id: Array[int, Shape["n_node"]],
        ng: int,
    ) -> Array[float, Shape["n_gates, 1"]]:

        node_thickness = jnp.where(
            node_thickness > 2, 0, node_thickness
        )  # Keep only meaningfulll thickness

        thickness = jax.ops.segment_max(
            data=node_thickness, segment_ids=node_gate_id, num_segments=ng
        )

        return thickness


# %%
class GateDistEncoding(nn.Module):

    def __call__(
        self,
        gate_2d_pos: Array[float, Shape["n_gate, xy"]],
        gate_init_id: Array[int, Shape["n_init"]],
    ) -> Array[float, Shape["n_gates, 1"]]:

        init_2d_post = gate_2d_pos[gate_init_id]

        dist_matrix = jnp.linalg.norm(
            init_2d_post[None] - gate_2d_pos[:, None], axis=-1
        )  # (n_gate, n_init)

        return jnp.min(dist_matrix, axis=1, keepdims=True)


#%%
class GateEmbedding(nn.Module):

    dim: int = 8
    clip_close_time: bool = False

    def setup(self):

        self.mlp = nn.Sequential(
            [
                nn.Dense(self.dim),
                nn.silu,
                nn.Dense(self.dim * 2),
                nn.silu,
                nn.Dense(self.dim),
            ]
        )

    def __call__(
        self,
        gate_features: Array[float, Shape["n_gate, dim"]],
        gate_times: Array[float, Shape["ts, n_gate, 2"]],
    ) -> Array[float, Shape["ts, n_gates, dim+2"]]:

        n_ts = gate_times.shape[0]

        if self.clip_close_time:
            # Assuming there is no pressure changes if the gate is closed more than 1s.
            close_time = gate_times[..., 1:2]
            close_time = jnp.clip(close_time, 0.0, 1.0)
            gate_times = jnp.concatenate([gate_times[..., :1], close_time], axis=-1)

        gate_features = jnp.repeat(gate_features[None], repeats=n_ts, axis=0)

        gate_features = jnp.concatenate([gate_features, gate_times], axis=-1)

        gate_features = gate_features * (gate_times[:, :, :1] > 0).astype(
            int
        )  # Only consider opened gates

        gate_features = self.mlp(gate_features)

        return gate_features

#%%
class GateAggLayer(nn.Module):

    dim: int = 8

    def setup(self):

        self.projector = nn.Sequential(
            [nn.Dense(self.dim), nn.silu, nn.Dense(self.dim)]
        )

        self.mix1 = nn.Sequential([nn.Dense(self.dim), nn.silu, nn.Dense(self.dim)])

        self.mix2 = nn.Sequential(
            [
                nn.DenseGeneral(self.dim, axis=-2),
                nn.silu,
                nn.DenseGeneral(self.dim, axis=-2),
            ]
        )

    def __call__(
        self, x: Array[float, Shape["n, dim"]]
    ) -> Array[float, Shape["dim, dim"]]:

        x = self.projector(x)  # (n, dim)

        x_max = jnp.max(x, axis=-2, keepdims=True)  # (1, dim)

        x_mix = x_max + x_max.swapaxes(-1, -2)  # (dim, dim)

        x_mix = self.mix1(x_mix)

        x_mix = self.mix2(x_mix)

        return x_mix


#%%
class GRU(nn.Module):

    dim: int = 32

    @nn.compact
    def __call__(self,x:Array[float,Shape['batch, n_seq, input_dim']]) -> Array[float,Shape['batch, n_seq, dim']]:

        GRUScan = nn.scan(
            nn.GRUCell,
            variable_broadcast="params",
            split_rngs={"params": False},
            in_axes=0,
            out_axes=0,
        )
        
        batch_size = x.shape[1]       

        gru = GRUScan(features=self.dim)

        carry_init = jnp.zeros(shape=(batch_size,self.dim))
        carry,x = gru(carry_init,x)

        return carry,x