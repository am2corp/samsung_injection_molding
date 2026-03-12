# %% ----------------------------------------
import flax.linen as nn
# %% ----------------------------------------
from model_pkg import ij_types as ijt
# %% ----------------------------------------
class Stem(nn.Module):
    features: int = 128
    
    @nn.compact
    def __call__(
        self,
        x: ijt.Array[float, ijt.Shape["batch seq input_dim"]]
    ) -> ijt.Array[float, ijt.Shape["batch seq features"]]:
        
        x = nn.Dense(self.features)(x)
        
        return x
# %% ----------------------------------------
