# %%

from jaxtyping import Float, Array

import jax
import jax.numpy as jnp
import flax.linen as nn

from .attention import PositionalAttention
from .ffn import FFN

# %%

class ValveNode2Node(nn.Module):
    
    position_head_size: int
    position_random_size: int
    value_head_size: int
    num_heads: int
    redraw: bool
    expansion: int
    use_bias: bool = False
    
    def setup(self):
        
        # AdaNorm networks
        self.node_ln = nn.LayerNorm(use_bias=False, use_scale=False)
        self.valve_ln = nn.LayerNorm(use_bias=False, use_scale=False)
        self.modulate_mlp = nn.Sequential(
            (
                jax.nn.silu,
                nn.Dense(
                    features=5 * self.num_heads * self.value_head_size,
                    use_bias=True,
                    kernel_init=jax.nn.initializers.zeros
                )
            )
        )
        
        # Attentions
        self.v2n_attn = PositionalAttention(
            position_head_size=self.position_head_size,
            random_feature_size=self.position_random_size,
            out_head_size=self.value_head_size,
            num_heads=self.num_heads,
            nonnegative_features=False,
            renormalize_attention=False,
            redraw=self.redraw,
            use_bias=self.use_bias
        )
        
        self.n2n_attn = PositionalAttention(
            position_head_size=self.position_head_size,
            random_feature_size=2 * self.position_random_size,
            out_head_size=self.value_head_size,
            num_heads=self.num_heads,
            nonnegative_features=True,
            renormalize_attention=True,
            redraw=self.redraw,
            use_bias=self.use_bias
        )
        
        # FFN
        self.ffn_ln = nn.LayerNorm(use_bias=False, use_scale=False)
        self.ffn1 = FFN(
            in_size=self.num_heads * self.value_head_size,
            out_size=self.num_heads * self.value_head_size,
            expansion=self.expansion,
            use_bias=self.use_bias
        )
        
        # Mask networks
        self.ffn2 = FFN(
            in_size=self.num_heads * self.value_head_size,
            out_size=1,
            expansion=self.expansion,
            use_bias=True
        )
        
    def __call__(
        self,
        node_position: Float[Array, 'batch N num_heads position_head_size'],
        node_value: Float[Array, 'batch N num_heads*value_head_size'],
        valve_position: Float[Array, 'batch M num_heads position_head_size'],
        valve_value: Float[Array, 'batch M num_heads*value_head_size'],
        valve_mask: Float[Array, 'batch M 1'],
        delta_t: Float[Array, 'num_heads*value_head_size']
    ) -> Float[Array, 'batch N num_heads*value_head_size']:
        
        # Adaptive Layer Norm 
        ln_args = self.modulate_mlp(delta_t)
        scale1, scale2, scale3, gate1, gate2 = jnp.split(ln_args, 5, axis=-1)
        
        # Attention
        bias = node_value
        
        valve_value = (1. + scale1) * self.valve_ln(valve_value)
        v2n_update = self.v2n_attn(
            query_position=node_position,
            key_position=valve_position,
            value=valve_value,
            mask=valve_mask,
        )
        
        node_value = (1. + scale2) * self.node_ln(node_value)
        n2n_update = self.n2n_attn(
            query_position=node_position,
            key_position=node_position,
            value=node_value,
        )
        
        update = v2n_update + n2n_update
        node_value = (gate1 + 1e-3) * update + bias
     
        # Pointwise MLP
        bias = node_value
        
        node_value = (1. + scale3) * self.ffn_ln(node_value)
        update = self.ffn1(node_value)
        
        node_value = (gate2 + 1e-3) * update + bias
        
        # Mask the result
        mask = nn.hard_sigmoid(self.ffn2(node_value))
        node_value = mask * node_value
        
        return node_value
    