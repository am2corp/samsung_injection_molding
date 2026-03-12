# %% ----------------------------------------
import jax
import jax.numpy as jnp
import flax.linen as nn
from typing import Optional
# %% ----------------------------------------
from model_pkg import ij_types as ijt
# %% ----------------------------------------
class LinearAttention(nn.Module):
    features: int = 128
    num_heads: int = 8
    block_init: ijt.Initializer = jax.nn.initializers.lecun_normal()
    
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
            kernel_init=self.block_init
        )
        
    def __call__(
        self,
        x: ijt.Array[float, ijt.Shape["batch seq_x features"]],
        y: Optional[ijt.Array[float, ijt.Shape["batch seq_y featurse"]]] = None
    ) -> ijt.Array[float, ijt.Shape["batch seq_x features"]]:
        
        # x.shape = (B,L,C)
        # y.shape = (B,M,C)
        
        if y is None:
            y = x
        k = nn.softmax(self.Wk(y)) # (B,L,H,C/H)
        v = self.Wv(y) # (B,L,H,C/H)
        q = nn.softmax(self.Wq(x)) # (B,L,H,C/H)
        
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