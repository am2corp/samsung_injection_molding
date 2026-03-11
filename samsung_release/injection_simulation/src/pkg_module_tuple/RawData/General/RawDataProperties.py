#%%
import typing as tp

import pandas as pd

from injection_simulation.src.pkg_module_tuple import Shape, DataFrame

#%%
# Maybe this is uselss. All Raw data starts from file -> pd.DataFramce / Array
class RawDataPropertiesProtocol(tp.Protocol):
    """A protocol defining the structure for raw properties data containers."""
    properties: pd.DataFrame

#%%
class RawDataPropertiesOnlyFloat(tp.NamedTuple):
    """
    A container for material and process properties, processed to ensure
    all values are floats.
    """
    properties: DataFrame[float,Shape['1, n_properties']]

    @classmethod
    def from_df(cls,
        properties_df:pd.DataFrame
    ) -> 'RawDataPropertiesOnlyFloat':
        """
        Loads properties data from a CSV, drops unnecessary columns, and
        converts all remaining columns to float type.

        It handles columns that may contain string representations of numbers
        by extracting the numeric part.

        Args:
            properties_csv: Path to the properties CSV file.

        Returns:
            An instance of RawDataPropertiesOnlyFloat with cleaned data.
        """
        
        properties_df = properties_df.drop(columns=[
            'ThermoplasticsMaterial', # string
            'VelocityPressureSwitchOverType', # string
            'D3', # 전부 0으로만 채워져 있어서 제외
            'A2' # 전부 51.6으로만 채워져 있어서 제외
        ])
        _pattern = r'(^\d+\.?\d*[eE]?[\+\-]?\d*)'

        for _col in properties_df:
            if properties_df[_col].dtype == float:
                continue

            else:
                properties_df[_col] = properties_df[_col].str.extract(_pattern).iloc[:,0].astype(float)

        return cls(properties=properties_df)


    @classmethod
    def from_file(cls,
        properties_csv:str
    ) -> 'RawDataPropertiesOnlyFloat':
        
        properties_df = pd.read_csv(properties_csv)

        return cls.from_df(properties_df=properties_df)
