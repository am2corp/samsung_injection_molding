# %% ----------------------------------------
import jax.numpy as jnp
import flax.linen as nn
# from einops import rearrange
# %% ----------------------------------------
from model_pkg import ij_types as ijt
# %% ----------------------------------------
def fourier_encoding(
    x: ijt.Array[float, ijt.Shape["batch seq dim"]],
    max_freq: int,
    features: int
) -> ijt.Array[float, ijt.Shape["batch seq (dim * features)"]]:
    
    # x.shape = (B,L,D)
    
    max_freq = jnp.log2(max_freq)
    
    coeff = jnp.logspace(
        start=0, 
        stop=jnp.log2(max_freq), 
        base=2, 
        num=features//2
    )
    
    x = jnp.einsum('c,...d->...dc', coeff, x) # (B, L, D, C)
    x = jnp.reshape(x, (*x.shape[:-2], -1))
    # x = rearrange(x, "... dim coeff -> ... (dim coeff)")
    cos_x = jnp.cos(x)
    sin_x = jnp.sin(x)
    x = jnp.concatenate([cos_x, sin_x], axis=-1)
    
    return x
# %% ----------------------------------------
class FourierStem(nn.Module):
    features: int = 128
    max_freq: int = 2**8
    
    @nn.compact
    def __call__(
        self,
        x: ijt.Array[float, ijt.Shape["batch seq dim"]]
    ) -> ijt.Array[float, ijt.Shape["batch seq features"]]:
        x = fourier_encoding(
            x, 
            max_freq=self.max_freq,
            features=self.features
        )    
        x = nn.Dense(self.features)(x)
        
        return x
# %% ----------------------------------------
