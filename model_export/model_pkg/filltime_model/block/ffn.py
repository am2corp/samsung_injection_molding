# %% ----------------------------------------
import jax
import jax.numpy as jnp
import flax.linen as nn
# %% ----------------------------------------
from model_pkg import ij_types as ijt
# %% ----------------------------------------
class FFN(nn.Module):
    features: int = 128
    num_regions: int = 4
    kernel_init: ijt.Initializer = jax.nn.initializers.lecun_normal()
    
    def setup(self):
        self.mlp = list(
            nn.Sequential([
                nn.Dense(4*self.features),
                nn.gelu,
                nn.Dense(
                    self.features,
                    kernel_init=self.kernel_init
                )
            ])
            for _ in range(self.num_regions)
        )
        
    def __call__(
        self, 
        x: ijt.Array[float, ijt.Shape["batch seq ch"]]
    ) -> ijt.Array[float, ijt.Shape["batch seq region ch"]]:

        # z.shape = (B,L,C)

        x = list(net(x) for net in self.mlp)
        x = jnp.stack(x, axis=-2) # (B,L,R,C)
        
        return x
# %% ----------------------------------------
# class FFN(nn.Module):
#     features: int = 128
#     num_regions: int = 4
#     kernel_init: ijt.Initializer = jax.nn.initializers.lecun_normal()
    
#     def setup(self):
#         # Explicitly define the layers so we can access intermediate steps
#         self.dense1_layers = [nn.Dense(4 * self.features) for _ in range(self.num_regions)]
#         self.dense2_layers = [nn.Dense(self.features, kernel_init=self.kernel_init,
#                                     use_bias=False) for _ in range(self.num_regions)]
        
#     def __call__(
#         self, 
#         x: ijt.Array[float, ijt.Shape["batch seq ch"]]
#     ) -> ijt.Array[float, ijt.Shape["batch seq region ch"]]:

#         jax.debug.print("--- New FFN Pass ---")
#         jax.debug.print("Max input: {}", jnp.max(jnp.abs(x)))
        
#         out_regions = []
#         # We will just trace the first region (index 0) to avoid spamming the console
#         for i in range(self.num_regions):
            
#             # 1. First Dense
#             h1 = self.dense1_layers[i](x)
#             if i == 0:
#                 jax.debug.print("Max after Dense 1: {}", jnp.max(jnp.abs(h1)))
            
#             # 2. GeLU Activation
#             h2 = nn.gelu(h1)
#             if i == 0:
#                 jax.debug.print("Max after GeLU: {}", jnp.max(jnp.abs(h2)))
            
#             # 3. Second Dense
#             h3 = self.dense2_layers[i](h2)
#             if i == 0:
#                 jax.debug.print("Max after Dense 2: {}", jnp.max(jnp.abs(h3)))
                
#             out_regions.append(h3)
            
#         x_out = jnp.stack(out_regions, axis=-2) # (B,L,R,C)
#         return x_out