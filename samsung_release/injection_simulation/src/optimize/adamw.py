# %%

import optax
from typing import Optional

# %%

# %%

Optimizer = optax.GradientTransformation

# %%

def get_adamw(
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    *,
    clip_value: Optional[float] = None,
    init_lr: float = 0.0,
    end_lr: float = 0.0,
    beta1: float = 0.9,
    beta2: float = 0.95,
    weight_decay: float = 0.1 
) -> Optimizer:
    
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=init_lr,
        peak_value=peak_lr,
        end_value=end_lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
    )
    
    if clip_value:
        adamw = optax.chain(
            optax.clip(clip_value),
            optax.adamw(
                learning_rate=schedule,
                b1=beta1,
                b2=beta2,
                weight_decay=weight_decay
            )
        )
        
    else:
        adamw = optax.adamw(
            learning_rate=schedule,
            b1=beta1,
            b2=beta2,
            weight_decay=weight_decay
        )
    
    return adamw
