# %%

from jaxtyping import Float, Int, Array

import jax
import jax.numpy as jnp
import flax.linen as nn

from .module import SIREN

# %%

class LinearEncoder(nn.Module):
    
    in_size: int
    out_size: int
    use_bias: bool
    
    def setup(self):
        
        self.dense = nn.Dense(
            features=self.out_size,
            use_bias=self.use_bias
        )
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes out_size']:
        
        x = self.dense(x)
        
        return x
    
# %%

class SIRENEncoder(nn.Module):
    
    in_size: int
    out_size: int
    depth: int
    use_bias: bool
    w0: float = 30.
    
    def setup(self):
        
        self.norm = nn.LayerNorm(
            feature_axes=-1,
            reduction_axes=1
        )
        
        self.siren = SIREN(
            in_size=self.in_size,
            hidden_size=self.out_size,
            out_size=self.out_size,
            depth=self.depth,
            use_bias=self.use_bias,
            w0=self.w0
        )
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes out_size']:
        
        x = self.siren(x)
        x = self.norm(x)
        
        return x
    
class MultiHeadSIRENEncoder(nn.Module):
    
    in_size: int
    head_size: int
    num_heads: int
    depth: int
    use_bias: bool
    w0: float = 30.
    
    def setup(self):
        
        self.siren = SIREN(
            in_size=self.in_size,
            hidden_size=self.num_heads * self.head_size,
            out_size=self.num_heads * self.head_size,
            depth=self.depth,
            use_bias=self.use_bias,
            w0=self.w0
        )

    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes num_heads head_size']:
        
        x = self.siren(x)
        x = x.reshape(*x.shape[:2], self.num_heads, self.head_size)
        
        return x

# %%
class TimeEncoder(nn.Module):
    
    out_size: int
    use_bias: bool = True
    frequency_size: int = 512
    max_period: int = 10000
    
    
    def setup(self):
        
        self.mlp = nn.Sequential(
            (
                nn.Dense(features=self.out_size, use_bias=True),
                jax.nn.silu,
                nn.Dense(features=self.out_size, use_bias=self.use_bias)
            )
        )
        
    def __call__(
        self,
        time: Float[Array, 'batch 1']
    ) -> Float[Array, 'batch out_size']:
        
        half = self.frequency_size // 2
        freqs = jnp.exp(
            -jnp.log(self.max_period) * jnp.arange(half, dtype=jnp.float32) / half
        )
        time = time * freqs
        time = jnp.concatenate((jnp.cos(time), jnp.sin(time)), axis=-1)
        time = self.mlp(time)
        
        return time
# class TimeEncoder(nn.Module):
    
#     out_size: int
    
#     def setup(self):
        
#         self.mlp = nn.Sequential(
#             (
#                 nn.Dense(features=self.out_size, use_bias=False),
#                 jax.nn.silu,
#                 nn.Dense(features=self.out_size, use_bias=False)
#             )
#         )
        
#     def __call__(
#         self,
#         time: Float[Array, '']
#     ) -> Float[Array, 'out_size']:
        
#         '''
#         # approximately or piecewise linear function seems more appropriate
#         '''
#         time = self.mlp(time[None])
        
#         return time

# %%

import einops

class FourierEncoder(nn.Module):
    
    in_size: int
    head_size: int
    num_heads: int
    use_bias: bool 
    num_frequency: int
    
    def setup(self):
        
        self.mlp = nn.Sequential(
            (
                nn.Dense(features=self.num_heads * self.head_size, use_bias=self.use_bias),
                nn.relu,
                nn.Dense(features=self.num_heads * self.head_size, use_bias=self.use_bias),
                nn.relu,
                nn.Dense(features=self.num_heads * self.head_size, use_bias=self.use_bias),
                nn.relu,
                nn.DenseGeneral(features=(self.num_heads, self.head_size), use_bias=self.use_bias),
                nn.tanh
            )
        )
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes num_heads head_size']:
        
        frequency = jnp.pi * (2 ** jnp.arange(self.num_frequency, dtype=jnp.float32))
        x = einops.einsum(x, frequency, 'b n i, c -> b n i c')
        x = einops.rearrange(x, 'b n i c -> b n (i c)')
        x = jnp.concatenate((jnp.cos(x), jnp.sin(x)), axis=-1)
        x = self.mlp(x)
        
        return x
