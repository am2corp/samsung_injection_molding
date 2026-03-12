# %%

from jaxtyping import Float, Array, Key
from typing import Tuple

import jax
import jax.numpy as jnp
import flax.linen as nn

# %%

_init = jax.nn.initializers.variance_scaling(
    scale=6.,
    mode='fan_in',
    distribution='uniform'
)

def weights_initializer(
    rng: Key,
    shape: Tuple[int],
    w0: float
) -> Float[Array, 'shape']:
    
    return w0 * _init(rng, shape)

# %%

class SineDense(nn.Module):
    
    in_size: int
    out_size: int
    use_bias: bool
    w0: float = 1.
    
    def setup(self):
        
        shape = (self.in_size, self.out_size)
        self.weights = self.param('weights', weights_initializer, shape, self.w0)
        if self.use_bias:
            self.bias = self.param('bias', jax.nn.initializers.zeros, (self.out_size,))
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes out_size']:
        
        x = jnp.einsum('...i,ij->...j', x, self.weights)
        if self.use_bias:
            x = x + self.bias
            
        return x
    
# %%

class SIREN(nn.Module):

    in_size: int
    hidden_size: int
    out_size: int
    depth: int
    use_bias: bool
    w0: float = 30.
    
    def setup(self):
        
        self.initial_layer = SineDense(
            in_size=self.in_size,
            out_size=self.hidden_size,
            use_bias=True,
            w0=self.w0
        )
        
        self.hidden_layers = list(
            SineDense(
                in_size=self.hidden_size,
                out_size=self.hidden_size,
                use_bias=True
            )
            for _ in range(self.depth - 2)
        )
        
        self.final_layer = SineDense(
            in_size=self.hidden_size,
            out_size=self.out_size,
            use_bias=self.use_bias
        )
        
    def __call__(
        self,
        x: Float[Array, 'batch nodes in_size']
    ) -> Float[Array, 'batch nodes hidden_size']:
        
        x = self.initial_layer(x)
        x = jnp.sin(x)
        
        for layer in self.hidden_layers:
            x = layer(x)
            x = jnp.sin(x)
            
        x = self.final_layer(x)
        
        return x
