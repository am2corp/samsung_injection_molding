# %%

from jaxtyping import Float, Array, Key
from typing import Optional

import jax
import jax.numpy as jnp

# %%

Precision = jax.lax.Precision

# %% softmax: exp(<x,y>)

def nonnegative_softmax_kernel_feature_fn(
    x: Float[Array, 'batch nodes heads head_size'],
    random_matrix: Float[Array, 'head_size out_size'],
    is_query: bool,
    *,
    precision: Optional[Precision] = None,
    normalize_data: bool = True,
    eps: float = 0.0001
) -> Float[Array, 'batch nodes heads out_size']:
    
    if normalize_data:
        normalizer = 1. / (jnp.sqrt(jnp.sqrt(x.shape[-1])))
    else:
        normalizer = 1.
        
    x = normalizer * x
    
    wx = jnp.einsum('...nhi,io->...nho', x, random_matrix, precision=precision)
    hx = jnp.sum(jnp.square(x), axis=-1, keepdims=True) / 2.
    
    if is_query:
        phi = jnp.exp(wx - hx - jnp.max(wx, axis=-1, keepdims=True) + eps)
    else:
        phi = jnp.exp(wx - hx - jnp.max(wx, axis=(1,-1), keepdims=True) + eps)
    
    phi = phi / jnp.sqrt(random_matrix.shape[1])
    
    return phi

def sincos_softmax_kernel_feature_fn(
    x: Float[Array, 'batch nodes heads head_size'],
    random_matrix: Float[Array, 'head_size out_size'],
    *,
    precision: Optional[Precision] = None,
    normalize_data: bool = True
) -> Float[Array, 'batch nodes heads out_size']:
    
    if normalize_data:
        normalizer = 1. / jnp.sqrt(jnp.sqrt(x.shape[-1]))
    else:
        normalizer = 1.
        
    x = normalizer * x
    
    wx = jnp.einsum('bnhi,io->bnho', x, random_matrix, precision=precision)
    hx = jnp.sum(jnp.square(x), axis=-1, keepdims=True) / 2.
    hx = jnp.exp(hx - jnp.max(hx, axis=1, keepdims=True))
    
    phi = jnp.concatenate((jnp.cos(wx), jnp.sin(wx)), axis=-1)
    phi = (hx * phi) / jnp.sqrt(random_matrix.shape[-1])
    
    return phi

# %% rbf: exp(-||x-y||^2 / 2)

def nonnegative_rbf_kernel_feature_fn(
    x: Float[Array, 'batch nodes heads head_size'],
    random_matrix: Float[Array, 'head_size out_size'],
    is_query: bool,
    *,
    normalize_data: bool = True,
    renormalize_attention: bool = False,
    precision: Optional[Precision] = None,
    eps: float = 0.0001
) -> Float[Array, 'batch nodes heads out_size']:
    
    if normalize_data:
        normalizer = 1. / (jnp.sqrt(jnp.sqrt(x.shape[-1])))
    else:
        normalizer = 1.
        
    x = jnp.sqrt(2) * normalizer * x
    
    wx = jnp.einsum('bnhi,io->bnho', x, random_matrix, precision=precision)
    hx = jnp.sum(jnp.square(x), axis=-1, keepdims=True)
    
    if renormalize_attention:
        if is_query:
            phi = jnp.exp(wx - hx - jnp.max(wx, axis=-1, keepdims=True))
        else:
            phi = jnp.exp(wx - hx - jnp.max(wx, axis=(1,-1), keepdims=True))
    else:
        phi = jnp.exp(wx - hx)
    
    phi = phi / jnp.sqrt(random_matrix.shape[1])
    
    return phi

def sincos_rbf_kernel_feature_fn(
    x: Float[Array, 'batch nodes heads head_size'],
    random_matrix: Float[Array, 'head_size out_size'],
    *,
    normalize_data: bool = True,
    precision: Optional[Precision] = None,
) -> Float[Array, 'batch nodes heads out_size']:
    
    if normalize_data:
        normalizer = 1. / jnp.sqrt(jnp.sqrt(x.shape[-1]))
    else:
        normalizer = 1.
        
    x = jnp.sqrt(2) * normalizer * x
    
    wx = jnp.einsum('bnhi,io->bnho', x, random_matrix, precision=precision)
    
    phi = jnp.concatenate((jnp.cos(wx), jnp.sin(wx)), axis=-1)
    phi = phi / jnp.sqrt(random_matrix.shape[-1])
    
    return phi

# %% functional: exp(-||p1-p2||^2) * exp(||x1-x2||^2)

def nonnegative_functional_kernel_feature_fn(
    p: Float[Array, 'batch nodes heads position_head_size'],
    x: Float[Array, 'batch nodes heads value_head_size'],
    random_matrix: Float[Array, 'position_head_size+value_head_size out_size'],
    is_query: bool,
    *,
    normalize_data: bool = True,
    renormalize_attention: bool = False,
    precision: Optional[Precision] = None,
    eps: float = 0.0001
) -> Float[Array, 'batch nodes heads out_size*value_head_size']:
    
    if normalize_data:
        x_norm = 1.0 / jnp.sqrt(jnp.sqrt(x.shape[-1]))
        p_norm = 1.0 / jnp.sqrt(jnp.sqrt(p.shape[-1]))
    else:
        x_norm = 1.0
        p_norm = 1.0
    
    p = jnp.sqrt(2) * p_norm * p
    x = jnp.sqrt(2) * x_norm * x
    
    if is_query:
        z = jnp.concatenate((p, x), axis=-1)
    else:
        z = jnp.concatenate((p, -x), axis=-1)
    
    wz = jnp.einsum('bnhi,io->bnho', z, random_matrix)
    hp = jnp.sum(jnp.square(p), axis=-1, keepdims=True)
    
    if renormalize_attention:
        if is_query:
            phi = jnp.exp(wz - hp - jnp.max(wz, axis=-1, keepdims=True) + eps)
        else:
            phi = jnp.exp(wz - hp - jnp.max(wz, axis=(1,-1), keepdims=True) + eps)
    else:
        phi = jnp.exp(wz - hp)
        
    phi = phi / jnp.sqrt(random_matrix.shape[-1])
    
    return phi

def sincos_functional_kernel_feature_fn(
    p: Float[Array, 'batch nodes heads position_head_size'],
    x: Float[Array, 'batch nodes heads value_head_size'],
    random_matrix: Float[Array, 'position_head_size+value_head_size out_size'],
    is_query: bool,
    *,
    normalize_data: bool = True,
    renormalize_attention: bool = True,
    precision: Optional[Precision] = None,
    eps: float = 0.0001
) -> Float[Array, 'batch nodes heads out_size']:
    
    if normalize_data:
        x_norm = 1.0 / jnp.sqrt(jnp.sqrt(x.shape[-1]))
        p_norm = 1.0 / jnp.sqrt(jnp.sqrt(p.shape[-1]))
    else:
        x_norm = 1.0
        p_norm = 1.0
    
    x = jnp.sqrt(2) * x_norm * x
    p = jnp.sqrt(2) * p_norm * p
    
    if is_query:
        z = jnp.concatenate((p, x), axis=-1)
    else:
        z = jnp.concatenate((p, -x), axis=-1)
    
    wz = jnp.einsum('bnhi,io->bnho', z, random_matrix)
    phi = jnp.concatenate((jnp.cos(wz), jnp.sin(wz)), axis=-1)
    
    hx = jnp.sum(jnp.square(x), axis=-1, keepdims=True)
    if renormalize_attention:
        if is_query:
            hx = jnp.exp(hx - jnp.max(hx, axis=-1, keepdims=True) + eps)
        else:
            hx = jnp.exp(hx - jnp.max(hx, axis=(1,-1), keepdims=True) + eps)
    else:
        hx = jnp.exp(hx)
    
    phi = (phi * hx) / jnp.sqrt(random_matrix.shape[-1])
    
    return phi
