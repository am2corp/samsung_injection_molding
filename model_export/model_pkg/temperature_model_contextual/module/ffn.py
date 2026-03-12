# %%

from jaxtyping import Float, Array
from typing import Callable

import jax
import jax.numpy as jnp
import flax.linen as nn

# %%

class FFN(nn.Module):
    
    in_size: int
    out_size: int
    expansion: int
    activation: Callable = jax.nn.gelu
    use_bias: bool = True
    
    def setup(self):
        
        self.layer1 = nn.Dense(features=self.in_size, use_bias=self.use_bias)
        self.layer2 = nn.Dense(features=self.in_size, use_bias=self.use_bias)
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes in_size']:
        
        x = self.layer1(x)
        x = self.activation(x)
        x = self.layer2(x)
        
        return x

# %%

class HeadLinear(nn.Module):
    
    head_size: int
    out_size: int
    use_bias: bool
    
    def setup(self):
        
        self.linear = nn.DenseGeneral(
            features=self.out_size,
            axis=-1,
            batch_dims=(0,),
            use_bias=self.use_bias
        )
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes num_heads head_size']
    )-> Float[Array, 'batch nodes num_heads out_size']:
        
        x = jnp.transpose(x, (2,0,1,3))
        x = self.linear(x)
        x = jnp.transpose(x, (1,2,0,3))
        
        return x
    
class HeadFFN(nn.Module):
    
    head_size: int
    expansion: int
    
    def setup(self):
        
        self.layer1 = HeadLinear(
            head_size=self.head_size,
            out_size=self.expansion * self.head_size,
            use_bias=True
        )
        self.layer2 = HeadLinear(
            head_size=self.expansion * self.head_size,
            out_size=self.head_size,
            use_bias=True
        )
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes num_heads head_size']
    ) -> Float[Array, 'batch nodes num_heads head_size']:
        
        x = self.layer1(x)
        x = jax.nn.gelu(x)
        x = self.layer2(x)
        
        return x
        