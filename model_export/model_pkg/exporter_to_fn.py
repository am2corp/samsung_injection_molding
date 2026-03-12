from jax.export import deserialize

def to_fn(ba: bytearray):
    return deserialize(ba).call