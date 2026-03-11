#%%
import typing as tp

import pandas as pd

from injection_simulation.src.pkg_module_tuple import Shape, DataFrame

#%%
class RawDataGatesProtocol(tp.Protocol):
    """A protocol defining the structure for raw gates data containers."""
    gates: pd.DataFrame

#%%
class RawDataGatesUniqueBottom(tp.NamedTuple):
    """
    A container for gate data, processed to ensure only the single lowest
    gate at each X, Y coordinate is retained.
    """
    gates: DataFrame[float,Shape['n_gates, n_features']]

    @classmethod
    def from_df(cls,
                gates_df:pd.DataFrame) -> RawDataGatesProtocol:
        
        """
        Loads gate data from a pd.DataFrame and filters for unique bottom gates.

        This method identifies gates that share the same X and Y coordinates
        and selects only the one with the minimum Z value, effectively finding
        the 'bottom' gate in a stacked configuration.

        Args:
            gates_csv: Path to the gates CSV file.

        Returns:
            An instance of RawDataGatesUniqueBottom containing the cleaned gate data.
        """
        
        gates_df = gates_df.set_index('NodeId')

        gates_df = gates_df[gates_df['ValveGateController'].notnull()]
        coord = gates_df[['X','Y','Z']].copy()
        coord = coord.round(decimals=5)
        idx_gate = coord.groupby(by=['X','Y'])['Z'].idxmin()
        gates_df = gates_df.loc[idx_gate]

        gates_df = gates_df.drop(columns=['Name'])

        return cls(gates=gates_df)

    @classmethod
    def from_file(cls,
        gates_csv:str
    ) -> RawDataGatesProtocol:
        
        """
        Load from file
        """

        gates_df = pd.read_csv(gates_csv)

        return cls.from_df(gates_df=gates_df)
