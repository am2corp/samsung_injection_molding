# %%

from jaxtyping import Float, Array

import jax
import flax.linen as nn

from .encoder import LinearEncoder, MultiHeadSIRENEncoder, TimeEncoder, FlowRateEncoder
from .processor import Processor
from .decoder import LinearDecoder
    
# %%

class Transformer(nn.Module):
    
    position_size: int
    position_head_size: int
    position_random_size: int
    value_size: int
    value_head_size: int
    out_size: int
    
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
            use_bias=True, 
            w0=self.w0
        )
        self.time_encoder = TimeEncoder(
            out_size=self.num_heads * self.value_head_size,
            frequency_size=256,
            max_period=10000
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
        self.node_decoder = LinearDecoder(
            in_size=self.num_heads * self.value_head_size,
            out_size=self.out_size,
            use_bias=True
        )
        
    def __call__(
        self,
        node_position: Float[Array, 'batch N position_size'],
        node_value: Float[Array, 'batch N value_size'],
        valve_position: Float[Array, 'batch M position_size'],
        valve_value: Float[Array, 'batch M value_size'],
        valve_mask: Float[Array, 'batch M 1'],
        delta_t: Float[Array, ''],
        flow_rate: Float[Array, '']
    ) -> Float[Array, 'batch N out_size']:
        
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
            context=delta_t
        )
        
        # Decoding
        node_value = jax.nn.relu(self.node_decoder(x=node_value))
        
        return node_value

# %%

# %%

class ContextualTransformer(nn.Module):
    
    position_size: int
    position_head_size: int
    position_random_size: int
    value_size: int
    value_head_size: int
    out_size: int
    
    num_heads: int
    num_blocks: int
        
    w0: float = 30.
    siren_depth: int = 3
    redraw: bool = True
    expansion: int = 2
    unit_time: float = 1.0
    flow_rate_scale: float = 0.01
    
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
            use_bias=True, 
            w0=self.w0
        )
        
        # Context encoding
        self.time_encoder = TimeEncoder(
            out_size=self.num_heads * self.value_head_size,
            frequency_size=256,
            max_period=10000
        )
        self.flow_encoder = FlowRateEncoder(
            out_size=self.num_heads * self.value_head_size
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
        self.node_decoder = LinearDecoder(
            in_size=self.num_heads * self.value_head_size,
            out_size=self.out_size,
            use_bias=True
        )
        
    def __call__(
        self,
        node_position: Float[Array, 'batch N position_size'],
        node_value: Float[Array, 'batch N value_size'],
        valve_position: Float[Array, 'batch M position_size'],
        valve_value: Float[Array, 'batch M value_size'],
        valve_mask: Float[Array, 'batch M 1'],
        delta_t: Float[Array, ''],
        flow_rate: Float[Array, ''],
    ) -> Float[Array, 'batch N out_size']:
        
        # Encoding
        node_position = self.position_encoder(x=node_position)
        node_value = self.node_encoder(x=node_value)
        valve_position = self.position_encoder(x=valve_position)
        valve_value = self.valve_encoder(x=valve_value)
        
        # Context Encoding
        delta_t = self.time_encoder(time=delta_t)
        flow_rate = self.flow_encoder(flow_rate=self.flow_rate_scale * flow_rate)
        context = delta_t + flow_rate
        # context = delta_t
        
        # Processing
        node_value = self.processor(
            node_position=node_position,
            node_value=node_value,
            valve_position=valve_position,
            valve_value=valve_value,
            valve_mask=valve_mask,
            context=context
        )
        
        # Decoding
        node_value = jax.nn.relu(self.node_decoder(x=node_value))
        
        return node_value
