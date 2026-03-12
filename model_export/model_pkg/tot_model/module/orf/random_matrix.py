# %%

from jaxtyping import Float, Array, Key
from typing import Union

import jax
import jax.numpy as jnp

# %%

class GaussianOrthogonalMatrix:
    
    def __init__(
        self,
        in_size: int,
        out_size: int,
        *,
        scaling: bool = False
    ):
        
        self.in_size = in_size
        self.out_size = out_size
        self.scaling = scaling
        self.key = jax.random.PRNGKey(815)
        
    def reset_key(
        self,
        key: Key
    ):
        self.key = key
        
    def sample_single_matrix(
        self,
        key: Key
    ) -> Float[Array, 'in_size in_size']:
        
        W = jax.random.normal(
            key=key,
            shape=(self.in_size, self.in_size)
        )
        q, _ = jnp.linalg.qr(W)
        q = jnp.transpose(q)
        
        return q
    
    def sample_random_matrix(self) -> Float[Array, 'in_size out_size']:
        
        rng = self.key
        num_blocks = self.out_size // self.in_size
        rng, sample_key = jax.random.split(rng)
        keys = jax.random.split(sample_key, num_blocks)
        
        W = jax.vmap(self.sample_single_matrix)(keys)
        W = jnp.vstack(W)
        
        if (self.out_size % self.in_size) > 0:
            rng, key = jax.random.split(rng)
            W_last = self.sample_single_matrix(key)
            W = jnp.concatenate((W, W_last[:self.out_size % self.in_size]),0)
        
        W = jnp.transpose(W)
        
        multiplier = self.get_multiplier()
        W = W * multiplier
        
        return W
    
    def get_multiplier(self) -> Union[Float[Array, 'out_size'], Float[Array, '']]:
        
        if self.scaling:
            multiplier = jnp.sqrt(self.in_size)
        else:
            W = jax.random.normal(
                key=self.key,
                shape=(self.in_size, self.out_size)
            )
            multiplier = jnp.linalg.norm(W, axis=0)
            
        return multiplier
