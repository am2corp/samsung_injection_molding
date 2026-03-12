# %% ----------------------------------------
import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Optional, Sequence

from jaxtyping import Float, Array
# %% ----------------------------------------

Initializer = jax.nn.initializers.Initializer

from model_pkg.filltime_model.block.pos_attention import LinearPosAttention
from model_pkg.filltime_model.block.linear_attention import LinearAttention
from model_pkg.filltime_model.block.ffn import FFN

#%%
class PositionBlock(nn.Module):
    features: int = 128
    num_heads: int = 8
    num_regions: int = 8
    num_cross: int = 1
    
    def setup(self):
        self.cross_attn = [
            LinearAttention(
                features=self.features,
                num_heads=self.num_heads,
                # block_init=jax.nn.initializers.ones # Do not use ones initializer which implies Inf values when the skipp connection is done
            )
            for _ in range(self.num_cross)
        ]
        
        self.ffn1 = FFN(
            features=self.features, 
            num_regions=self.num_regions,
            # kernel_init=jax.nn.initializers.zeros
        )
        
        self.self_attn = LinearPosAttention(
            features=self.features,
            num_heads=self.num_heads,
            # block_init=jax.nn.initializers.zeros
        )
        
        self.ffn2 = FFN(
            features=self.features,
            num_regions=self.num_regions,
            # kernel_init=jax.nn.initializers.zeros
        )
        
        self.norm1 = nn.LayerNorm()
        self.norm2 = nn.LayerNorm()
        self.norm3 = nn.LayerNorm()
        self.norm4 = nn.LayerNorm()
        
    def __call__(
        self,
        x: Float[Array, "batch seq features"],
        pos_x: Float[Array, "batch seq pos_dim"],
        y: Sequence[Float[Array,"batch ... y_dim"]],
        g: Float[Array, "batch seq region"],
    ) -> Float[Array, "batch seq features"]:
    
        # x.shape = (B,L,C)
        # y[i].shape = (B,M) or (B,P,M)
        # g.shape = (B,L,R)
        
        g = jnp.expand_dims(g, axis=-1)
        
        ## first skip connection
        bias = x

        z_list = list()
        for feature, attn in zip(y, self.cross_attn):
            
            if len(feature.shape) == 2:
                feature = jnp.expand_dims(feature, 1)
            
            z = attn(x=x, y=feature) # (B,L,C)
            z_list.append(z)
        
        z = sum(z_list) / self.num_cross
        z = self.norm1(z + bias)
        
        bias = z
        z = self.ffn1(z) # (B,L,R,C)
        z *= g
        z = jnp.sum(z, axis=-2) # (B,L,C)
        z = self.norm2(z + bias)
        
        # second skip connection
        bias = z

        z = self.self_attn(query_input=pos_x,
                        key_input=pos_x,
                        value_input=z)
        z = self.norm3(z + bias)
        
        # Mixture
        z = self.ffn2(z)
        z *= g
        z = jnp.sum(z, axis=-2)
        z = self.norm4(z + bias)
        
        return z
    