# %% ----------------------------------------
import jax
import flax.linen as nn
import typing as tp
# %% ----------------------------------------
from model_pkg import ij_types as ijt
from model_pkg.filltime_model import block
# %% ----------------------------------------
class InputsMoMoEGNOT(tp.NamedTuple):
    X: ijt.Array[float, ijt.Shape["batch node_idx xyz"]]
    cf: tp.Sequence[ijt.Array[float, ijt.Shape["batch ... properties"]]]
    cf_gating: block.InputsMoMoEGating

    @property
    def shape(self):
        return jax.tree_map(jax.numpy.shape, self)


class ArgMoMoEGating(tp.NamedTuple):
    features: int = 64
    max_freq: tp.Optional[int] = None
    depth_expert: int = 4
    depth_moe: int = 4
    num_expert: int = 4
    num_moe: int = 4
    top_k_expert: tp.Optional[int] = 2
    top_k_moe: tp.Optional[int] = 2
    num_cross_expert: int = 1
    num_cross_moe: int = 1

class MoMoEGNOT(nn.Module):
    num_blocks: int = 4
    features: int = 128
    num_heads: int = 8
    num_cross: int = 1
    out_dims: int = 1
    cf_max_freq: int = 2**8
    gating_arg: ArgMoMoEGating = ArgMoMoEGating()
    
    def setup(self):
        self.stem = block.Stem(features=self.features)
        self.cross_stem = list(
            block.FourierStem(
                features=self.features,
                max_freq=self.cf_max_freq
            ) 
            for _ in range(self.num_cross)
        )

        self.gating = block.MoMoEGating(
            features=self.gating_arg.features,
            max_freq=self.gating_arg.max_freq,
            num_expert=self.gating_arg.num_expert,
            num_moe=self.gating_arg.num_moe,
            top_k_expert=self.gating_arg.top_k_expert,
            top_k_moe=self.gating_arg.top_k_moe,
            depth_expert=self.gating_arg.depth_expert,
            depth_moe=self.gating_arg.depth_moe,
            num_cross_expert=self.gating_arg.num_cross_expert,
            num_cross_moe=self.gating_arg.num_cross_moe
        )

        self.blocks = list(
            block.HNABlock(
                features=self.features,
                num_heads=self.num_heads,
                num_regions=self.gating_arg.num_expert,
                num_cross=self.num_cross
            )
            for _ in range(self.num_blocks)
        )
        self.proj = block.Projection(out_dim=self.out_dims)

    def __call__(
        self,
        node_position: ijt.Array[float, ijt.Shape["batch node_idx xyz"]],
        properties: ijt.Array[float, ijt.Shape["batch ... dim_properties"]],
        gates: ijt.Array[float, ijt.Shape["batch gate_idx xyz+vgc"]],
        density: ijt.Array[float, ijt.Shape["batch density_idx xyzn"]]

    ) -> ijt.Array[float, ijt.Shape["batch node_idx 1"]]:

        x = node_position
        y_c = (properties,)
        mix_moe = (gates,)
        mix_expert = (density,)
        # y_g = inputs.cf_gating

        x = self.stem(x)
        
        y_c = list(
            stem(feature)
            for stem, feature in zip(self.cross_stem, y_c)
        )
        g = self.gating(x, mix_moe=mix_moe, mix_expert=mix_expert) #y_g)
        
        for block in self.blocks:
            x = block(x=x, y=y_c, g=g)
            
        x = self.proj(x)
        return x
# %% ----------------------------------------

class MoMoEGNOTwDist2Gate(nn.Module):
    num_blocks: int = 4
    features: int = 128
    num_heads: int = 8
    num_cross: int = 1
    out_dims: int = 1
    cf_max_freq: int = 2**8
    gating_arg: ArgMoMoEGating = ArgMoMoEGating()
    
    def setup(self):
        self.stem = block.Stem(features=self.features)
        self.cross_stem = list(
            block.FourierStem(
                features=self.features,
                max_freq=self.cf_max_freq
            ) 
            for _ in range(self.num_cross)
        )

        self.gating = block.MoMoEGating(
            features=self.gating_arg.features,
            max_freq=self.gating_arg.max_freq,
            num_expert=self.gating_arg.num_expert,
            num_moe=self.gating_arg.num_moe,
            top_k_expert=self.gating_arg.top_k_expert,
            top_k_moe=self.gating_arg.top_k_moe,
            depth_expert=self.gating_arg.depth_expert,
            depth_moe=self.gating_arg.depth_moe,
            num_cross_expert=self.gating_arg.num_cross_expert,
            num_cross_moe=self.gating_arg.num_cross_moe
        )

        self.init_encoding = block.DistEncoding(
                    factor_min=32,
                    factor_max=128,
                    features=self.features
            )
        self.gate_stem = nn.Dense(features=self.features,
                                  kernel_init=jax.nn.initializers.ones,
                                  bias_init=jax.nn.initializers.zeros)

        self.blocks = list(
            block.PositionBlock(
                features=self.features,
                num_heads=self.num_heads,
                num_regions=self.gating_arg.num_expert,
                num_cross=self.num_cross
            )
            for _ in range(self.num_blocks)
        )

        self.proj = block.Projection(out_dim=self.out_dims)
    
    def forward_init(self,
                    init_dist:  ijt.Array[float, ijt.Shape["batch node_idx 1"]],
                    flow_rate: float,
                    ) ->  ijt.Array[float, ijt.Shape["batch node_idx features"]]: 
        """
        
            exp^{ \gamma * dist } * gate_value(flow_rate)
        """

        weights = self.init_encoding(dist=init_dist) # (B, N, features)
        gate_value = self.gate_stem(inputs=jax.numpy.full(shape=init_dist.shape[:2] + (1,), fill_value=flow_rate)) # (B, N, 1)
        
        return weights * gate_value

    def __call__(
        self,
        node_position: ijt.Array[float,  ijt.Shape["batch node_idx xyz"]],
        properties: ijt.Array[float,  ijt.Shape["batch ... dim_properties"]],
        gates: ijt.Array[float,  ijt.Shape["batch gate_idx xyz+vgc"]],
        density: ijt.Array[float,  ijt.Shape["batch density_idx xyzn"]],
        init_dist: ijt.Array[float,  ijt.Shape["batch node_idx 1"]],
    ) -> ijt.Array[float,  ijt.Shape["batch node_idx 1"]]:

        pos = node_position
        y_c = (properties,)
        mix_moe = (gates,)
        mix_expert = (density,)

        x = self.forward_init(init_dist=init_dist,flow_rate=properties[0,0,0])

        pos = self.stem(pos)

        y_c = list(
            stem(feature)
            for stem, feature in zip(self.cross_stem, y_c)
        )
        g = self.gating(pos, mix_moe=mix_moe, mix_expert=mix_expert) #y_g)
        
        for block in self.blocks:
            x = block(x=x, pos_x=pos, y=y_c, g=g)
            
        x = self.proj(x)
        return x