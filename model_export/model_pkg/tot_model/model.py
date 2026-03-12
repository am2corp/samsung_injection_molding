# %%

# from jaxtyping import Float, Int, Array

import jax
import jax.numpy as jnp
import flax.linen as nn

from .module import FFN
from .encoder import LinearEncoder, MultiHeadSIRENEncoder, TimeEncoder
from .encoder import FourierEncoder
from .processor import Processor, LinearProcessor
from .decoder import LinearDecoder, Classifier
from .decoder import MaskDecoder
from ..ij_types import Array, Shape

# %%

class TotTransformer(nn.Module):
    
    position_size: int
    position_head_size: int
    position_random_size: int
    value_size: int
    value_head_size: int
    
    num_heads: int
    num_blocks: int
        
    w0: float = 30.
    siren_depth: int = 3
    redraw: bool = True
    expansion: int = 2
    unit_time: float = 1.0
    
    def setup(self):
        
        # Encoding
        self.node_encoder = LinearEncoder(
            in_size=self.value_size,
            out_size=self.num_heads * self.value_head_size,
            use_bias=False
        )
        self.valve_encoder = LinearEncoder(
            in_size=self.value_size,
            out_size=self.num_heads * self.value_head_size,
            use_bias=False
        )
        self.position_encoder = MultiHeadSIRENEncoder(
            in_size=self.position_size,
            head_size=self.position_head_size,
            num_heads=self.num_heads,
            depth=self.siren_depth,
            use_bias=True,  # since the origin and view point of meshpoints are fixed 
            w0=self.w0
        )
        self.time_encoder = TimeEncoder(
            out_size=self.num_heads * self.value_head_size,
        )

        # Processing
        self.processor = Processor(
            position_head_size=self.position_head_size,
            position_random_size=self.position_random_size,
            value_head_size=self.value_head_size,
            num_heads=self.num_heads,
            num_blocks=self.num_blocks,
            redraw=self.redraw,
            expansion=self.expansion,
            use_bias=False
        )
        
        # Decoding
        self.node_decoder_temp = LinearDecoder(
            in_size=self.num_heads * self.value_head_size,
            out_size=1,
            use_bias=True
        )

        self.node_decoder_filltime = LinearDecoder(
            in_size=self.num_heads * self.value_head_size,
            out_size=1,
            use_bias=True
        )
        
    def __call__(
        self,
        node_position: Array[float, Shape['batch | elem_idx | xyz(=3)']],
        node_value: Array[float, Shape['batch | elem_idx | temp+filltime(=2)']],
        valve_position: Array[float, Shape['batch | gate_idx | xyz(=3)']],
        valve_value: Array[float, Shape['batch | gate_idx | temp(=1)']],
        valve_mask: Array[float, Shape['batch | gate_idx | onoff(=1)']],
        delta_t: Array[float, Shape['']]
    ) -> Array[float, Shape['batch | elem_idx | temp+filltime(=2)']]:
        
        # Encoding
        node_position = self.position_encoder(x=node_position)
        node_value = self.node_encoder(x=node_value)
        valve_position = self.position_encoder(x=valve_position)
        valve_value = self.valve_encoder(x=valve_value)

        delta_t = self.time_encoder(time=delta_t)
        
        # Processing
        node_value = self.processor(
            node_position=node_position,
            node_value=node_value,
            valve_position=valve_position,
            valve_value=valve_value,
            valve_mask=valve_mask,
            delta_t=delta_t
        )
        
        # Decoding
        # Mask decoder doesn't work well
        temp_value = jax.nn.relu(self.node_decoder_temp(x=node_value))
        filltime_value = jax.nn.relu(self.node_decoder_filltime(x=node_value)) - 1

        node_value = jnp.concatenate([temp_value, filltime_value], axis = -1)
        
        return node_value
    
# %%
