# %% ----------------------------------------
import flax.linen as nn
# %% ----------------------------------------
from model_pkg import ij_types as ijt
# %% ----------------------------------------
class Projection(nn.Module):
    out_dim: int = 128
    
    @nn.compact
    def __call__(
        self,
        x: ijt.Array[float, ijt.Shape["batch seq input_dim"]]
    ) -> ijt.Array[float, ijt.Shape["batch seq out_dim"]]:
        
        x = nn.Dense(self.out_dim)(x)
        
        return x
# %% ----------------------------------------
