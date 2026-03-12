# %% ----------------------------------------
from jax import export
import jax
import jax.numpy as jnp
import typing as tp

from model_pkg import ij_types as ijt
# %% ----------------------------------------
class Exporter(tp.NamedTuple):
    apply_fn: tp.Callable
    params: ijt.ParamsDict
    init_fn: tp.Optional[tp.Callable] = None

    def get_shape_dtype_struct(
        self, 
        shape: str, 
        dtype: jnp.dtype,
        scope: export.SymbolicScope
    ) -> jax.ShapeDtypeStruct:
        return jax.ShapeDtypeStruct(export.symbolic_shape(
            shape_spec=shape, scope=scope
        ), dtype=dtype)
    
    def get_shape_dtype_struct_dict(
        self,
        shape_dtype_dict: tp.Dict[str,tp.Tuple[str,jnp.dtype]],
        scope: export.SymbolicScope
    ) -> tp.Dict[str, jax.ShapeDtypeStruct]:
        struct_dict = dict()
        for k, v in shape_dtype_dict.items():
            if isinstance(v, str):
                struct_dict[k] = self.get_shape_dtype_struct(v, jnp.float32, scope)
            else:
                struct_dict[k] = self.get_shape_dtype_struct(v[0], v[1], scope)
        return struct_dict

    def __call__(
        self, 
        **shape_dtypes: tp.Dict[str,tp.Tuple[str,jnp.dtype]]
    ) -> export.Exported:
        return self.export(**shape_dtypes)

    def apply_with_shape(
        self, 
        **shape_dtypes: tp.Dict[str,tp.Tuple[str,jnp.dtype]]
    ) -> export.Exported:
        dyn_scope = export.SymbolicScope()
        struct_dict = self.get_shape_dtype_struct_dict(shape_dtypes, scope=dyn_scope)
        return export.export(self.apply_fn)(params=self.params, **struct_dict)

    def init_with_shape(
        self, 
        **shape_dtypes: tp.Dict[str,tp.Tuple[str,jnp.dtype]]
    ) -> export.Exported:
        dyn_scope = export.SymbolicScope()
        struct_dict = self.get_shape_dtype_struct_dict(shape_dtypes, scope=dyn_scope)
        return export.export(self.init_fn)(
            rngs = self.get_shape_dtype_struct("2,", jnp.uint32, dyn_scope),
            **struct_dict
        )
# %% ----------------------------------------

