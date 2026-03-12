# %%

from jaxtyping import Float, Array, Key
from typing import Optional

import jax

from .random_matrix import GaussianOrthogonalMatrix
from .feature_map import nonnegative_softmax_kernel_feature_fn, sincos_softmax_kernel_feature_fn
from .low_rank_attention import LowRankAttention

# %%

Precision = jax.lax.Precision

# %%

def get_fast_softmax_attention(
    head_size: int,
    random_feature_size: int,
    *,
    numerical_stabilizer: float = 0.000001,
    ortho_scaling: bool = False,
    redraw_features: bool = True,
    nonnegative_features: bool = True
):
    
    matrix_creator = GaussianOrthogonalMatrix(
        in_size=head_size,
        out_size=random_feature_size,
        scaling=ortho_scaling
    )
    
    if nonnegative_features:
        
        def feature_fn(
            x: Float[Array, 'batch nodes heads head_size'],
            random_matrix: Float[Array, 'head_size random_feature_size'],
            is_query: bool,
            precision: Optional[Precision],
            normalize_data: bool = True
        ) -> Float[Array, 'batch nodes heads random_feature_size']:
            
            feature = nonnegative_softmax_kernel_feature_fn(
                x=x,
                random_matrix=random_matrix,
                is_query=is_query,
                normalize_data=normalize_data,
                precision=precision
            )
            
            return feature
        
    else:
        
        def feature_fn(
            x: Float[Array, 'batch nodes heads head_size'],
            random_matrix: Float[Array, 'head_size random_feature_size'],
            is_query: bool,
            precision: Optional[Precision],
            normalize_data: bool = True
        ) -> Float[Array, 'batch nodes heads random_feature_size']:
            
            del is_query
            
            feature = sincos_softmax_kernel_feature_fn(
                x=x,
                random_matrix=random_matrix,
                normalize_data=normalize_data,
                precision=precision
            )
            
            return feature

    fast_attention = LowRankAttention(
        matrix_creator=matrix_creator,
        feature_fn=feature_fn,
        renormalize_attention=True,
        numerical_stabilizer=numerical_stabilizer,
        redraw_features=redraw_features
    )
    
    attention_fn = fast_attention.dot_product_attention
    
    return attention_fn
