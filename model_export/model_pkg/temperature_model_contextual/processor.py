# %%

from jaxtyping import Float, Array
import flax.linen as nn

from .module import ValveNode2Node
    
# %%

class Processor(nn.Module):
    
    position_head_size: int
    position_random_size: int
    value_head_size: int
    num_heads: int
    num_blocks: int
    redraw: bool
    expansion: int
    use_bias: bool
    
    def setup(self):

        self.blocks = list(
            ValveNode2Node(
                position_head_size=self.position_head_size,
                position_random_size=self.position_random_size,
                value_head_size=self.value_head_size,
                num_heads=self.num_heads,
                redraw=self.redraw,
                expansion=self.expansion,
                use_bias=self.use_bias
            )
            for _ in range(self.num_blocks)
        )
        
    def __call__(
        self,
        node_position: Float[Array, 'batch N num_heads position_head_size'],
        node_value: Float[Array, 'batch N num_heads*value_head_size'],
        valve_position: Float[Array, 'batch M num_heads position_head_size'],
        valve_value: Float[Array, 'batch M num_heads*value_head_size'],
        valve_mask: Float[Array, 'batch M 1'],
        context: Float[Array, 'num_heads*value_head_size']
    ) -> Float[Array, 'batch N num_heads*value_head_size']:
        
        for block in self.blocks:
            node_value = block(
                node_position=node_position,
                node_value=node_value,
                valve_position=valve_position,
                valve_value=valve_value,
                valve_mask=valve_mask,
                context=context
            )        
        
        return node_value
