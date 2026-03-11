# %%

import optax
from typing import Optional

# %%

# %%

Optimizer = optax.GradientTransformation

# %%

def get_ada_belief(
    peak_lr: float,
    warmup_steps: int,
    total_steps: int,
    *,
    clip_value: Optional[float] = None,
    init_lr: float = 0.0,
    end_lr: float = 0.0,
    beta1: float = 0.9,
    beta2: float = 0.95
) -> Optimizer:
    
    schedule = optax.warmup_cosine_decay_schedule(
        init_value=init_lr,
        peak_value=peak_lr,
        end_value=end_lr,
        warmup_steps=warmup_steps,
        decay_steps=total_steps,
    )
    
    if clip_value:
        ada_belief = optax.chain(
            optax.clip(clip_value),
            optax.adabelief(
                learning_rate=schedule,
                b1=beta1,
                b2=beta2,
            )
        )
        
    else:
        ada_belief = optax.adabelief(
            learning_rate=schedule,
            b1=beta1,
            b2=beta2
        )
    
    return ada_belief
