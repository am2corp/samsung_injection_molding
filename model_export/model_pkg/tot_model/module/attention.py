# %%

from jaxtyping import Float, Array
from typing import Optional

import jax
import jax.numpy as jnp
import flax.linen as nn
from functools import partial

from .orf import get_fast_softmax_attention
from .orf import get_fast_rbf_attention
from .orf import get_fast_functional_attention

# %%

Precision = jax.lax.Precision

# %%
    
class PositionalAttention(nn.Module):
    
    position_head_size: int
    random_feature_size: int
    out_head_size: int
    num_heads: int
    nonnegative_features: bool
    renormalize_attention: bool
    redraw: bool
    precision: Optional[Precision] = None
    use_bias: bool = True
    
    def setup(self):
        
        dense = partial(
            nn.DenseGeneral,
            kernel_init=nn.linear.default_kernel_init,
            bias_init=jax.nn.initializers.zeros,
            precision=self.precision
        )
        
        self.Wv = dense(
            axis=-1,
            features=(self.num_heads, self.out_head_size),
            use_bias=self.use_bias
        )
        
        self.attention_fn = get_fast_rbf_attention(
            head_size=self.position_head_size,
            random_feature_size=self.random_feature_size,
            renormalize_attention=self.renormalize_attention,
            nonnegative_features=self.nonnegative_features,
            redraw_features=self.redraw,
        )
        
        self.proj = nn.DenseGeneral(
            axis=(-2,-1),
            features=self.num_heads * self.out_head_size,
            use_bias=self.use_bias
        )
        
    def __call__(
        self,
        query_position: Float[Array, 'batch N num_heads position_head_size'],
        key_position: Float[Array, 'batch M num_heads position_head_size'],
        value: Float[Array, 'batch M num_heads*value_head_size'],
        mask: Optional[Float[Array, 'batch M 1']] = None,
    ) -> Float[Array, 'batch N num_heads*out_head_size']:
        
        v = self.Wv(value)
        
        if mask is not None:
            v = mask[...,None] * v
        
        v = self.attention_fn(
            query=query_position,
            key=key_position,
            value=v
        )
        
        v = self.proj(v)
        
        return v
    
# %%
    
class LinearAttention(nn.Module):
    '''
    Linear Attention whose key and query are only the position representations.
    '''
    
    position_head_size: int
    out_head_size: int
    num_heads: int
    renormalize: bool
    use_bias: bool
    
    def setup(self):
        
        dense = partial(
            nn.DenseGeneral,
            kernel_init=nn.linear.default_kernel_init,
            bias_init=jax.nn.initializers.zeros
        )
        
        self.Wv = dense(
            axis=-1,
            features=(self.num_heads, self.out_head_size),
            use_bias=self.use_bias
        )
        
        self.proj = nn.DenseGeneral(
            axis=(-2,-1),
            features=self.num_heads * self.out_head_size,
            use_bias=self.use_bias
        )
        
    def __call__(
        self,
        query_position: Float[Array, 'batch N num_heads position_head_size'],
        key_position: Float[Array, 'batch M num_heads position_head_size'],
        value: Float[Array, 'batch M num_heads*value_head_size'],
        mask: Optional[Float[Array, 'batch M 1']] = None,
    ) -> Float[Array, 'batch N num_heads*out_head_size']:
        
        # Value projection
        v = self.Wv(value)
        
        if mask is not None:
            v = mask[...,None] * v
        
        # Attention
        Z = jnp.einsum('bmhi,bmhj->bhij', key_position, v)
        W = jnp.einsum('bnhi,bhij->bnhj', query_position, Z)
        
        # Normalization
        if self.renormalize:
            T = jnp.sum(key_position, axis=1, keepdims=True)
            R = jnp.sum(query_position * T, axis=-1, keepdims=True) 
            R = jnp.reciprocal(R)
            W = W * R

        # Final projection
        v = self.proj(W)
        
        return v


    