# %%
import jax
import flax.linen as nn
import jax.numpy as jnp

import typing as tp

from model_pkg.ij_types import Array, Shape

from model_pkg.CoverRearClampForce.Layers import (
    GateEmbedding,
    NodeEmbedding,
    GateDistEncoding,
    GateAggLayer,
)


# %%
class NodeGateMLPBound(nn.Module):

    dim: int = 256

    def setup(self):

        self.node_embedding = NodeEmbedding()

        self.gate_embedding = GateEmbedding(dim=self.dim, clip_close_time=False)

        self.gate_dist_encoding = GateDistEncoding()

        self.gate_aggregator = GateAggLayer(dim=self.dim)

        self.decoder = nn.Sequential(
            [
                nn.Dense(self.dim),
                nn.silu,
                nn.Dense(self.dim),
                nn.silu,
                nn.Dense(1),
                jnp.square,
            ]
        )

    def __call__(
        self,
        node_thickness: Array[float, Shape["n_nodes, 1"]],
        node_gate_id: Array[int, Shape["n_node"]],
        gate_coord: Array[float, Shape["n_gate, xy"]],
        gate_init_state: Array[int, Shape["n_gate, 1"]],
        gate_area: Array[float, Shape["n_gate, 1"]],
        gate_last2bound: Array[float, Shape["n_gates, 3"]],
        gate_times: Array[float, Shape["ts, n_gates, 2"]],
        gate_init_id: Array[int, Shape["n_gate"]],
        properties: Array[float, Shape["1, n_prop"]],
    ) -> tp.Tuple[Array[float, Shape["n_node, 1"]], Array[float, Shape["n_gates, 1"]]]:

        gate_features = jnp.concatenate(
            [gate_coord, gate_init_state, gate_area], axis=1
        )
        ng = gate_features.shape[0]

        properties = jnp.repeat(properties, repeats=ng, axis=0)

        thickness = self.node_embedding(
            node_thickness=node_thickness, node_gate_id=node_gate_id, ng=ng
        )

        gate_dist = self.gate_dist_encoding(
            gate_2d_pos=gate_features[..., :2], gate_init_id=gate_init_id
        )

        gate_features = jnp.concatenate(
            [gate_features, gate_dist, properties, thickness, gate_last2bound], axis=-1
        )

        gate_features = self.gate_embedding(
            gate_features=gate_features, gate_times=gate_times
        )  # (ts,n_gates,dim)

        gate_mixed = self.gate_aggregator(gate_features)  # (ts,d,d)

        gate_mixed = jnp.sum(gate_mixed, axis=-2)  # (ts,d)

        x = self.decoder(gate_mixed)

        return x