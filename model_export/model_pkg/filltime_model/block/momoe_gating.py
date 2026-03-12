# %% ----------------------------------------
import flax.linen as nn
import typing as tp
import jax
import jax.numpy as jnp
# %% ----------------------------------------
from model_pkg import ij_types as ijt
from model_pkg.filltime_model.block.fourier_stem import fourier_encoding, FourierStem
from model_pkg.filltime_model.block.linear_attention import LinearAttention
# %% ----------------------------------------
class Gating(nn.Module):
    features: int = 64
    max_freq: int = 2**10
    num_regions: int = 4
    
    @nn.compact
    def __call__(
        self,
        x: ijt.Array[float, ijt.Shape["batch seq dim"]]
    ) -> ijt.Array[float, ijt.Shape["batch seq region"]]:
        
        # x.shape = (B,L,D)
        
        x = fourier_encoding(x, max_freq=self.max_freq, features=self.features)
        x = nn.Dense(self.features)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.features)(x)
        x = nn.gelu(x)
        x = nn.Dense(self.num_regions)(x)
        x = nn.softmax(x) # (B,L,R)
        
        return x
# %% ----------------------------------------
class TopKSoftmax(tp.NamedTuple):
    k: int = 2
    axis: int = -1
    default_value: float = -1e6

    def apply(self, arr: jax.Array) -> jax.Array:
        sorted_arr = jnp.sort(arr, axis=self.axis)
        cond_list = [
            (arr == sorted_arr[...,-(n+1)][...,jnp.newaxis])
            for n in range(self.k)
        ]
        choice_list = [arr]*self.k
        z = jnp.select(cond_list, choice_list, self.default_value)
        return jax.nn.softmax(z)
    
    def __call__(self, arr: jax.Array) -> jax.Array:
        return self.apply(arr)
# %% ----------------------------------------
class AttentionGating(nn.Module):
    features: int = 64
    max_freq: tp.Optional[int] = None
    num_regions: int = 4
    depth: int = 4
    top_k: tp.Optional[int] = 2
    
    def setup(self):
        self.linear = nn.Dense(self.features)
        self.att_ls = [
            LinearAttention(
                features=self.features, 
                num_heads=self.num_regions
            ) for _ in range(self.depth-1)
        ]
        self.last_att = LinearAttention(features=self.num_regions, num_heads=2)

        self.norm_ls = [nn.LayerNorm() for _ in range(self.depth-1)]
        self.softmax = nn.softmax if self.top_k is None else TopKSoftmax(k=self.top_k)

    def __call__(
        self, 
        x: ijt.Array[float, ijt.Shape["batch seq feature"]],
        y: tp.Optional[tp.Sequence[ijt.Array[float, ijt.Shape["batch ... y_dim"]]]] = None
    ) -> ijt.Array[float, ijt.Shape["batch seq feature"]]:
        if self.max_freq is not None:
            z = fourier_encoding(x, max_freq=self.max_freq, features=self.features)
            z = self.linear(z)
        else:
            z = x
        for att, norm in zip(self.att_ls, self.norm_ls):
            z = norm(z + att(z))
        return self.softmax(self.last_att(z))        
# %% ----------------------------------------
class CrossGate(nn.Module):
    features: int = 64
    num_regions: int = 4
    num_cross: int = 1

    def setup(self):
        self.cross_attn = [
            LinearAttention(
                features=self.features, 
                num_heads=self.num_regions
            ) for _ in range(self.num_cross)
        ]

    def __call__(
        self,
        x: ijt.Array[float, ijt.Shape["batch seq feature"]],
        y: tp.Optional[tp.Sequence[ijt.Array[float, ijt.Shape["batch ... y_dim"]]]] = None
    ) -> ijt.Array[float, ijt.Shape["batch seq feature"]]:

        if y is None:
            y = [x]

        z_list = list()
        for features, attn in zip(y,self.cross_attn):
            z = attn(x = x,y = features)
            z_list.append(z)

        z = sum(z_list) / self.num_cross
        return z
# %% ----------------------------------------
class CrossAttentionGating(nn.Module):
    """
        Gating Layer with the possibility to use cross features.

        To disable cross features, please set the parameter num_cross = 1 and use __call__(self,x,None) instead of __call__(self,x,y)
        
    """
    features: int = 64
    max_freq: tp.Optional[int] = None
    num_regions: int = 4
    depth: int = 4
    top_k: tp.Optional[int] = 2
    num_cross: int = 1
    
    def setup(self):
        self.linear = nn.Dense(self.features)
        self.gate_ls = [
            CrossGate(
                features=self.features, 
                num_regions=self.num_regions,
                num_cross = self.num_cross
            ) for _ in range(self.depth-1)
        ]
        self.last_att = CrossGate(features=self.num_regions, num_regions=2, num_cross = self.num_cross)

        self.norm_ls = [nn.LayerNorm() for _ in range(self.depth-1)]
        self.softmax = nn.softmax if self.top_k is None else TopKSoftmax(k=self.top_k)

    def __call__(
        self, 
        x: ijt.Array[float, ijt.Shape["batch seq feature"]], 
        y: tp.Optional[tp.Sequence[ijt.Array[float, ijt.Shape["batch ... y_dim"]]]] = None
    ) -> ijt.Array[float, ijt.Shape["batch seq region"]]:
        if self.max_freq is not None:
            z = fourier_encoding(x, max_freq=self.max_freq, features=self.features)
            z = self.linear(z)
        else:
            z = x
        for att, norm in zip(self.gate_ls, self.norm_ls):
            z = norm(z + att(z,y))
        return self.softmax(self.last_att(z,y)) 
# %% ----------------------------------------
class InputsMoMoEGating(tp.NamedTuple):
    mix_moe: tp.Sequence[ijt.Array[float, ijt.Shape["batch ... dim"]]]
    mix_expert: tp.Sequence[ijt.Array[float, ijt.Shape["batch ... dim"]]]

class MoMoEGating(nn.Module):
    features: int = 64
    max_freq: tp.Optional[int] = None
    num_expert: int = 4
    num_moe: int = 4
    top_k_expert: tp.Optional[int] = 2
    top_k_moe: tp.Optional[int] = 2
    depth_expert: int = 4
    depth_moe: int = 4
    num_cross_expert: int = 1
    num_cross_moe: int = 1
    
    def setup(self):
        assert (self.features >= self.num_expert) and (self.features >= self.num_moe)

        self.moe_ls = [CrossAttentionGating(
            features=self.features,
            max_freq=self.max_freq,
            num_regions=self.num_expert,
            depth=self.depth_expert,
            top_k=self.top_k_expert,
            num_cross=self.num_cross_expert
        ) for _ in range(self.num_moe)]

        self.moe_weight = CrossAttentionGating(
            features=self.features,
            max_freq=self.max_freq,
            num_regions=self.num_moe,
            depth=self.depth_moe,
            top_k=self.top_k_moe,
            num_cross=self.num_cross_moe
        )

        self.moe_cross_stem = list(
            FourierStem(
                features=self.features,
                max_freq=self.max_freq
            ) 
            for _ in range(self.num_cross_moe)
        )

        self.exp_cross_stem = list(
            FourierStem(
                features=self.features,
                max_freq=self.max_freq
            ) 
            for _ in range(self.num_cross_expert)
        )

    def __call__(self, 
        x: ijt.Array[float, ijt.Shape["batch seq feature"]], 
        # y: InputsMoMoEGating
        mix_moe: tp.Sequence[ijt.Array[float, ijt.Shape["batch ... dim"]]],
        mix_expert: tp.Sequence[ijt.Array[float, ijt.Shape["batch ... dim"]]]
    ) -> ijt.Array[float, ijt.Shape["batch seq region"]]:
        
        y_moe = list(
            stem(feature)
            for stem, feature in zip(self.moe_cross_stem, mix_moe) #y.mix_moe)
        )

        y_expert = list(
            stem(feature)
            for stem, feature in zip(self.exp_cross_stem, mix_expert) # y.mix_expert)
        )

        w = self.moe_weight(x,y_moe) # (B,L,M)
        w = jnp.expand_dims(w, axis=-2) # (B,L,1,M)
        g_ls = list()
        for g in self.moe_ls:
            g_ls.append(g(x,y_expert)) # [(B,L,R)] * M
        g_arr = jnp.stack(g_ls, axis=-1) # (B,L,R,M)
        gw = jnp.sum(g_arr*w, axis=-1) # (B,L,R)
        return gw
    
    @classmethod
    def Inputs(
        cls, 
        mix_moe: tp.Sequence[ijt.Array[float, ijt.Shape["batch ... dim"]]],
        mix_expert: tp.Sequence[ijt.Array[float, ijt.Shape["batch ... dim"]]]
    ) -> InputsMoMoEGating:
        return InputsMoMoEGating(mix_moe=mix_moe, mix_expert=mix_expert)
# %% ----------------------------------------