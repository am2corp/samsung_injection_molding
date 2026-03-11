#%%
import typing as tp

import pandas as pd

from injection_simulation.src.pkg_module_tuple import Shape, DataFrame

#%%
class RawDataVGCProtocol(tp.Protocol):
    """A protocol defining the structure for raw VGC data containers."""
    vgc: pd.DataFrame

#%%
class RawDataVGCTrigger(tp.NamedTuple):
    """
    A container for Valve Gate Controller (VGC) data, processed to be
    in a numerical format suitable for modeling.
    """
    vgc: DataFrame[float,Shape['n_gates, n_features']]

    @classmethod
    def from_df(cls,
                vgc_df: pd.DataFrame
                ) -> RawDataVGCProtocol:
        
        """
        Loads VGC data from a CSV and cleans it.

        This involves:
        - Selecting relevant columns.
        - Mapping categorical string values ('Open'/'Close') to integers.
        - Converting time strings (e.g., "1.2 s") to float values.
        - Adjusting the initial state based on trigger conditions.

        Args:
            vgc_csv: Path to the VGC CSV file.

        Returns:
            An instance of RawDataVGCTrigger with cleaned data.
        """

        _vgc_columns = ['Name', 'InitialStateOfValveGate', 'Trigger',
                        'AtNodeNo','OpenAt', 'CloseAt','DelayTime']
        
        vgc_df = vgc_df[_vgc_columns].copy()

        vgc_df['InitialStateOfValveGate'] = vgc_df['InitialStateOfValveGate'].map(lambda x: 1 if x=='Open' else 0)
        vgc_df['Trigger'] = vgc_df['Trigger'].map(lambda x: 1 if x=='Time' else 0)
        vgc_df['OpenAt'] = vgc_df['OpenAt'].str[:-2].astype(float)
        vgc_df['CloseAt'] = vgc_df['CloseAt'].str[:-2].astype(float)

        _mask = (vgc_df['Trigger']==1)&(vgc_df['OpenAt']==0)
        vgc_df.loc[_mask, 'InitialStateOfValveGate'] = 1

        return cls(vgc=vgc_df)

    @classmethod
    def from_file(cls,
        vgc_csv:str
    ) -> RawDataVGCProtocol:
        
        vgc_df = pd.read_csv(vgc_csv)

        return cls.from_df(vgc_df=vgc_df)