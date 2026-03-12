# %%

from jaxtyping import Float, Array
from typing import Callable

import jax
import jax.numpy as jnp
import flax.linen as nn

# %%

class MaskDecoder(nn.Module):
    
    in_size: int
    out_size: int
    use_bias: bool = True
    
    def setup(self):
        
        self.clf = nn.Sequential(
            (
                nn.Dense(features=self.in_size, use_bias=self.use_bias),
                nn.relu,
                nn.Dense(features=1, use_bias=self.use_bias),
                nn.hard_sigmoid
            )
        )
        
        self.decoder = nn.Sequential(
            (
                nn.Dense(features=self.in_size, use_bias=False),
                nn.relu,
                nn.Dense(features=self.out_size, use_bias=False)
            )
        )

    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes out_size']:
        
        mask = self.clf(x)
        x = self.decoder(x)
        x = mask * x
        
        return x
        
# %%

class LinearDecoder(nn.Module):
    
    in_size: int
    out_size: int
    use_bias: bool = True
    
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

class Classifier(nn.Module):
    
    in_size: int
    hidden_size: int
    activation: Callable = jax.nn.silu
    
    def setup(self):
        
        self.mlp = nn.Sequential(
            (
                nn.Dense(features=self.hidden_size, use_bias=True),
                self.activation,
                nn.Dense(features=1, use_bias=True)
            )
        )
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes 1']:
        
        x = self.mlp(x)
        
        return x

class ContextualDecoder(nn.Module):
    
    in_size: int
    out_size: int
    use_bias: bool = True
    
    def setup(self):
        
        self.norm = nn.LayerNorm(use_bias=False, use_scale=False)
        self.norm_mlp = nn.Sequential(
            (
                jax.nn.silu,
                nn.Dense(
                    features=2 * self.in_size, 
                    use_bias=True,
                    kernel_init=jax.nn.initializers.zeros
                )
            )
        )
        
        self.linear1 = nn.Dense(features=self.in_size, use_bias=True)
        self.linear2 = nn.Dense(features=self.out_size, use_bias=True)
        
        
    def __call__(
        self,
        x: Float[Array, 'N M in_size'],
        context: Float[Array, 'D']
    ) -> Float[Array, 'batch out_size']:
        
        norm_args = self.norm_mlp(context)
        shift, scale = jnp.split(norm_args, 2, axis=-1)
        
        x = jnp.mean(x, axis=1)
        x = self.linear1(x)
        x = self.norm(x) * (1 + scale) + shift
        x = self.linear2(x)
        
        return x
        