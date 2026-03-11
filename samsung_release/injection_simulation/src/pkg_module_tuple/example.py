# %%
import typing as tp
import pandas as pd
import numpy as np
import jax
import flax.linen as nn
# %%
Ts = tp.TypeVarTuple("Ts")
Shape = tp.Literal

class Array(jax.Array, tp.Generic[*Ts]): pass
class DataFrame(pd.DataFrame, tp.Generic[*Ts]): pass
class Series(pd.Series, tp.Generic[*Ts]): pass

a: DataFrame[int, Shape["test"]]

"""
1. 필요한 데이터 로드 -> RawDataForClampforce. Protocol 사용하여 가지고잇어야할 데이터 정리

2. Feature 생성: Protocol 기반으로 로드된 데이터에 대한 전처리 및 raw 데이터 기반으로 만들 수 있는 Feature 계산/생성

3. DataSetClampForce: RawData -> Feature 를 거쳐가며 만들어진 데이터 셋트. 개념적으로 1 instance = 1 sample (?)

Array 를 넘어 PyTree 방식으로 처리 할 수 있도록.

"""
class RawDataForClampForce(tp.NamedTuple):
    coord: pd.DataFrame
    udm: tp.Sequence[str]
    clampforce: pd.DataFrame
    density: pd.DataFrame # 계속 여러군데에서 반복 사용되는 Feat라면, 아예 RawData계산할때 포함시켜버려도 오케이

    @classmethod
    def from_files(
        cls,
        coord_csv: str,
        udm: str,
        clampforce_csv: str
    ):
        ...

class CoordRawDataProtocol(tp.Protocol, tp.Generic[*Ts]):
    coord: DataFrame[*Ts]

class FeatCoord(tp.NamedTuple):
    xyz: np.ndarray
    density: np.ndarray

    @classmethod
    def from_rawdata(cls, raw_data: CoordRawDataProtocol[Shape["x=100, y=100, t=100"]]) -> "FeatCoord":
        raw_data.coord
        ...


class FeatClampForce(tp.NamedTuple):
    timestep: np.ndarray
    clampforce: np.ndarray

    @classmethod
    def from_rawdata(cls, raw_data: RawDataForClampForce) -> "FeatClampForce":
        raw_data.coord
        raw_data.clampforce
        ...

class DataSetClampForce(tp.NamedTuple):
    coord: np.ndarray
    density: np.ndarray
    clampforce: FeatClampForce

    @classmethod
    def from_rawdata(cls, raw_data: RawDataForClampForce):
        feat_coord = FeatCoord.from_rawdata(raw_data)
        feat_clampforce = FeatClampForce.from_rawdata(raw_data)
        return DataSetClampForce(
            coord=feat_coord.xyz,
            density=feat_coord.density,
            clampforce=feat_clampforce
        )
    
    @classmethod
    def from_files(
        cls,
        coord_csv: str,
        udm: str,
        clampforce_csv: str
    ):
        ...