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

# %%

class TimeEncoder(nn.Module):
    
    out_size: int
    frequency_size: int = 256
    max_period: int = 10000
    
    def setup(self):
        
        self.mlp = nn.Sequential(
            (
                nn.Dense(features=self.out_size, use_bias=True),
                jax.nn.silu,
                nn.Dense(features=self.out_size, use_bias=True)
            )
        )
        
    def __call__(
        self,
        time: Float[Array, '']
    ) -> Float[Array, 'out_size']:
        
        frequency = jnp.exp(
            -jnp.log(self.max_period) * jnp.arange(self.frequency_size, dtype=jnp.float32)
        )
        time = jnp.concatenate((jnp.sin(time * frequency), jnp.cos(time * frequency)), axis=-1)
        time = self.mlp(time)
        
        return time

# %%

class FlowRateEncoder(nn.Module):
    
    out_size: int
    
    def setup(self):
        
        self.mlp = nn.Sequential(
            (
                nn.Dense(features=self.out_size, use_bias=True),
                jax.nn.silu,
                nn.Dense(features=self.out_size, use_bias=True)
            )
        )
        
    def __call__(
        self,
        flow_rate: Float[Array, '']
    ) -> Float[Array, 'out_size']:
        
        flow_rate = flow_rate * jnp.ones(shape=(1))
        flow_rate = self.mlp(flow_rate)
        
        return flow_rate
        