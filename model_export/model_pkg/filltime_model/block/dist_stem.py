# %% ----------------------------------------
import jax
import flax.linen as nn
import typing as tp
from model_pkg import ij_types as ijt
# %% ----------------------------------------
class DistEncoding():
    
    def __init__(self,
                 features: int=128,
                 factor_min: float=1e-1,
                 factor_max: float=4.):

        self.factors = jax.numpy.linspace(start=factor_min,stop=factor_max,num=features)

    def __call__(self,
                 dist: ijt.Array[float, ijt.Shape["... 1"]]):
        
        factors = self.factors.reshape((dist.ndim-1) * (1,) + (len(self.factors),))
        return jax.numpy.exp(- (dist * factors))
        
# %% ----------------------------------------