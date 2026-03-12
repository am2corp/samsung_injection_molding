# %% ----------------------------------------
import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Optional

from jaxtyping import Float, Array
# %% ----------------------------------------

Initializer = jax.nn.initializers.Initializer
# %% ----------------------------------------
class LinearPosAttention(nn.Module):
    features: int = 128
    num_heads: int = 8
    block_init: Initializer = jax.nn.initializers.lecun_normal()
    
    def setup(self):
        
        head_dim = self.features // self.num_heads
        self.Wq = nn.DenseGeneral(
            features=(self.num_heads, head_dim), 
            use_bias=False
        )
        self.Wv = nn.DenseGeneral(
            features=(self.num_heads, head_dim),
            use_bias=False
        )
        self.Wk = nn.DenseGeneral(
            features=(self.num_heads, head_dim),
            use_bias=False
        )
        self.proj = nn.Dense(
            features=self.features,
            kernel_init=self.block_init,
            use_bias=False
        )
        
    def __call__(
        self,
        query_input: Float[Array, "batch seq_x features"],
        key_input: Optional[Float[Array, "batch seq_y featurse"]],
        value_input: Optional[Float[Array, "batch seq_y featurse"]],
    ) -> Float[Array, "batch seq_x features"]:

        k = nn.softmax(self.Wk(key_input)) # (B,L,H,C/H)
        v = self.Wv(value_input) # (B,L,H,C/H)
        q = nn.softmax(self.Wq(query_input)) # (B,L,H,C/H)
        
        kv = jnp.einsum('...I,...J->...IJ', k, v)
        kv = jnp.sum(kv, axis=1) # (B,H,C/H,C/H)
        
        k_sum = jnp.sum(k, axis=1, keepdims=True)
        alpha = q*k_sum
        alpha = jnp.sum(alpha, axis=-1, keepdims=True) # (B,L,H,1)
        
        z = jnp.einsum('...LHC,...HMC->...LHM', q, kv) # (B,L,H,C/H)
        z /= alpha
        z = jnp.reshape(z, (*z.shape[:-2], -1)) # (B,L,C)
        
        z = self.proj(z) # (B,L,C)
        
        return z
# %% ----------------------------------------