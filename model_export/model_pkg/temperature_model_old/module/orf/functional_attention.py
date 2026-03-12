# %%

from jaxtyping import Float, Array, Key
from typing import Optional

import jax

from .random_matrix import GaussianOrthogonalMatrix
from .feature_map import nonnegative_functional_kernel_feature_fn
from .feature_map import sincos_functional_kernel_feature_fn
from .low_rank_attention import PositionalLowRankAttention

# %%

Precision = jax.lax.Precision

# %%

def get_fast_functional_attention(
    position_head_size: int,
    value_head_size: int,
    random_feature_size: int,
    *,
    renormalize_attention: bool = False,
    nonnegative_features: bool = True,
    ortho_scaling: bool = False,
    numerical_stabilizer: float = 0.000001,
    redraw_features: bool = True,
):
    
    matrix_creator = GaussianOrthogonalMatrix(
        in_size=position_head_size + value_head_size,
        out_size=random_feature_size,
        scaling=ortho_scaling
    )
    
    if nonnegative_features:
        
        def feature_fn(
            position: Float[Array, 'batch nodes heads position_head_size'],
            x: Float[Array, 'batch nodes heads value_head_size'],
            random_matrix: Float[Array, 'position_head_size random_feature_size'],
            is_query: bool,
            normalize_data: bool = True,
            precision: Optional[Precision] = None
        ) -> Float[Array, 'batch nodes heads random_feature_size*position_head_size']:
            
            feature = nonnegative_functional_kernel_feature_fn(
                p=position,
                x=x,
                random_matrix=random_matrix,
                is_query=is_query,
                normalize_data=normalize_data,
                renormalize_attention=renormalize_attention,
                precision=precision,
            )
            
            return feature
        
    else:
        
        def feature_fn(
            position: Float[Array, 'batch nodes heads position_head_size'],
            x: Float[Array, 'batch nodes heads value_head_size'],
            random_matrix: Float[Array, 'position_head_size random_feature_size'],
            is_query: bool,
            normalize_data: bool = True,
            precision: Optional[Precision] = None,
        ) -> Float[Array, 'batch nodes heads random_feature_size*position_head_size']:
            
            feature = sincos_functional_kernel_feature_fn(
                p=position,
                x=x,
                random_matrix=random_matrix,
                is_query=is_query,
                normalize_data=normalize_data,
                renormalize_attention=renormalize_attention,
                precision=precision
            )
            
            return feature
        
    fast_attention = PositionalLowRankAttention(
        matrix_creator=matrix_creator,
        feature_fn=feature_fn,
        renormalize_attention=renormalize_attention,
        numerical_stabilizer=numerical_stabilizer,
        redraw_features=redraw_features
    )
    
    attention_fn = fast_attention.dot_product_attention
    
    return attention_fn
