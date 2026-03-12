# %%

from jaxtyping import Float, Array, Key
from typing import Callable, Tuple

import jax
import jax.numpy as jnp

from .random_matrix import GaussianOrthogonalMatrix

# %%

class LowRankAttention:
    
    def __init__(
        self,
        matrix_creator: GaussianOrthogonalMatrix,
        feature_fn: Callable,
        renormalize_attention: bool,
        numerical_stabilizer: float,
        redraw_features: bool
    ):
        
        self.matrix_creator = matrix_creator
        self.random_matrix = matrix_creator.sample_random_matrix()
        
        self.feature_fn = feature_fn
        
        self.renormalize_attention = renormalize_attention
        self.numerical_stabilizer = numerical_stabilizer
        self.redraw_features = redraw_features
        
    def draw_weights(
        self,
        key: Key
    ) -> Float[Array, 'head_size random_feature_size']:
        
        matrix_rng, _ = jax.random.split(key)
        self.matrix_creator.reset_key(key=matrix_rng)
        random_matrix = self.matrix_creator.sample_random_matrix()
        
        return random_matrix
    
    def dot_product_attention(
        self,
        query: Float[Array, 'batch nodes heads head_size'],
        key: Float[Array, 'batch nodes heads head_size'],
        value: Float[Array, 'batch nodes heads out_head_size'],
        dtype=jnp.float32,
        bias=None,
        mask=None,
        axis=None,
        broadcast_dropout=True,
        dropout_rng=None,
        dropout_rate=0.,
        deterministic=False,
        precision=None
    ) -> Float[Array, 'batch nodes heads out_head_size']:
        
        if self.redraw_features:
            query_seed = jax.lax.convert_element_type(
                jnp.ceil(jnp.sum(query) * 10000000.0), 
                jnp.int32
            )
            query_key = jax.random.PRNGKey(query_seed)
            self.random_matrix = self.draw_weights(key=query_key)
            
        query_prime = self.feature_fn(
            x=query,
            random_matrix=self.random_matrix,
            is_query=True,
            precision=precision
        )
        key_prime = self.feature_fn(
            x=key,
            random_matrix=self.random_matrix,
            is_query=False,
            precision=precision
        )
        
        Z = jnp.einsum('bnhi,bnhj->bhij', key_prime, value, precision=precision)
        W = jnp.einsum('bnhi,bhij->bnhj', query_prime, Z, precision=precision)
        
        if self.renormalize_attention:
            T = jnp.sum(key_prime, axis=1, keepdims=True)
            R = jnp.sum(query_prime * T, axis=-1, keepdims=True)
            R = R + 2 * self.numerical_stabilizer * (jnp.abs(R) <= self.numerical_stabilizer)
            R = jnp.reciprocal(R)
            W = W * R
            return W
        else:
            return W
            
# %%

class PositionalLowRankAttention:
    
    def __init__(
        self,
        matrix_creator: GaussianOrthogonalMatrix,
        feature_fn: Callable,
        renormalize_attention: bool,
        numerical_stabilizer: float,
        redraw_features: bool
    ):
        
        self.matrix_creator = matrix_creator
        self.random_matrix = matrix_creator.sample_random_matrix()
        
        self.feature_fn = feature_fn
        
        self.renormalize_attention = renormalize_attention
        self.numerical_stabilizer = numerical_stabilizer
        self.redraw_features = redraw_features
        
    def draw_weights(
        self,
        key: Key
    ) -> Float[Array, 'head_size random_feature_size']:
        
        matrix_rng, _ = jax.random.split(key)
        self.matrix_creator.reset_key(key=matrix_rng)
        random_matrix = self.matrix_creator.sample_random_matrix()
        
        return random_matrix
    
    def dot_product_attention(
        self,
        position: Float[Array, 'batch nodes heads position_head_size'],
        query: Float[Array, 'batch nodes heads value_head_size'],
        key: Float[Array, 'batch nodes heads value_head_size'],
        value: Float[Array, 'batch nodes heads out_head_size'],
        dtype=jnp.float32,
        bias=None,
        mask=None,
        axis=None,
        broadcast_dropout=True,
        dropout_rng=None,
        dropout_rate=0.,
        deterministic=False,
        precision=None
    ) -> Float[Array, 'batch nodes heads out_head_size']:
        
        if self.redraw_features:
            query_seed = jax.lax.convert_element_type(
                jnp.ceil(jnp.sum(query) * 10000000.0), 
                jnp.int32
            )
            query_key = jax.random.PRNGKey(query_seed)
            self.random_matrix = self.draw_weights(key=query_key)
            
        query_prime = self.feature_fn(
            position=position,
            x=query,
            random_matrix=self.random_matrix,
            is_query=True
        )
        key_prime = self.feature_fn(
            position=position,
            x=key,
            random_matrix=self.random_matrix,
            is_query=False
        )
        
        Z = jnp.einsum('bnhi,bnhj->bhij', key_prime, value, precision=precision)
        W = jnp.einsum('bnhi,bhij->bnhj', query_prime, Z, precision=precision)
        
        if self.renormalize_attention:
            T = jnp.sum(key_prime, axis=1, keepdims=True)
            R = jnp.sum(query_prime * T, axis=-1, keepdims=True)
            R = R + 2 * self.numerical_stabilizer * (jnp.abs(R) <= self.numerical_stabilizer)
            R = jnp.reciprocal(R)
            W = W * R
            return W
        else:
            return W
                