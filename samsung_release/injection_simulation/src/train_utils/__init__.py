from injection_simulation.src.train_utils.logger import get_logger
from injection_simulation.src.train_utils.batch import Batch, make_batch
from injection_simulation.src.train_utils.trainer import (
    get_adamw, get_adam, loss_fn_filltime, loss_fn_temp, FilltimeTrainer, TempTrainer, Trainer
)

from jax.export import deserialize

def to_fn(ba: bytearray):
    return deserialize(ba).call