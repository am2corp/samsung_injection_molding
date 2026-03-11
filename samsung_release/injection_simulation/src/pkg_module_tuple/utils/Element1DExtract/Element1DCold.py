# %%
from pathlib import Path

import numpy as np
import pandas as pd

import typing as tp

import re

import injection_simulation.src.pkg_module_tuple.utils.Element1DExtract.TSETColdRunnerExtractor as TE
import injection_simulation.src.pkg_module_tuple.utils.Element1DExtract.TSETFromUDM as TSU
import injection_simulation.src.pkg_module_tuple.utils.Element1DExtract.Element1DFromUDM as EDU

from dataclasses import dataclass

# %%

COLDGATE_TCODE = 40427
COLDRUNNER_TCODE = 40420

@dataclass
class Element1DCold:
    """Element 1D dataset for COLD RUNNER
    Can load .csv files and .udm files and process to obtain a single Datafarame (self.df).

    Processing steps:

        1) Load TCODE data describing the Cold Runner (1D Element) of the project
        2) Load TSET data which describe the geometry for a given 1D element (index)
        3) Load Coordinates
        4) Merge TCODE <- TSET
        5) Merge TCODe <- Coordinates

    usage_example:

        element= Element1DCold()
        element.load_1d_data_from_csv(path=sample_path / 'runnerElement.csv')
        element.load_coordinates(path=sample_path / 'coordinates.csv')
        element.load_tset_from_csv(path=sample_path / 'tcode_runner.csv')

        element.merge_with_coordinates()
        element.merge_with_tset()

    """

    df: pd.DataFrame = None
    tset_df: pd.DataFrame = None
    coord_df: pd.DataFrame = None

    def load_tset_from_csv(self, path: str) -> None:

        tset_df = pd.read_csv(path)
        self.load_tset_from_df(tset_df=tset_df)

    def load_tset_form_udm(self, path: str) -> None:
        tset_data = TSU.udm2pd(path)
        extractor = TE.TSETColdRunnerExtractor(tset_data=tset_data)
        self.tset_df = extractor.process_tsets()

    def load_tset_from_df(self,tset_df:pd.DataFrame):
        tset_df = tset_df['TSET Block']
        extractor = TE.TSETColdRunnerExtractor(tset_data=tset_df)
        self.tset_df = extractor.process_tsets()

    def load_1d_data_from_csv(self, path: str) -> None:

        df = pd.read_csv(path, index_col=0)
        self.load_1d_data_from_df(df)

    def load_1d_data_from_df(self,df:pd.DataFrame):

        if df.index.name!='ElementIndex':
            df = df.set_index('ElementIndex')

        df = df[(df["TsetType"] == COLDGATE_TCODE) | (df["TsetType"] == COLDRUNNER_TCODE)]
        self.df = df

    def load_1d_data_from_udm(self, path: str) -> None:

        df = EDU.udm2pd(udm_path=path)
        df = df[(df["TsetType"] == COLDGATE_TCODE) | (df["TsetType"] == COLDRUNNER_TCODE)]

        self.df = df

    def load_coordinates(self, path: str):
        self.coord_df = pd.read_csv(path, index_col=0)

    def load_coordinates_df(self,
                            coordinates_df:pd.DataFrame):
        self.coord_df= coordinates_df

    def merge_with_tset(self):

        if not (self.df is None and self.tset_df is None):
            self.df = self.df.merge(
                right=self.tset_df,
                left_on=["TsetType", "TsetLabel"],
                right_index=True,
                how="left",
            )
        else:
            print("<<1D element>> and <<TSET>> DataFrames are not loaded")

    def merge_with_coordinates(self,
                            coord_df:pd.DataFrame = None):
        
        if not coord_df is None:
            self.coord_df = coord_df

        if not (self.coord_df is None):

            node_idx = np.intersect1d(self.df[["Node1", "Node2"]], self.coord_df.index)
            coord_runner = self.coord_df.loc[node_idx]

            self.df = self.df.merge(
                right=coord_runner[["X", "Y", "Z"]].rename(
                    columns={"X": "X_Node1", "Y": "Y_Node1", "Z": "Z_Node1"}
                ),
                left_on="Node1",
                right_index=True,
                how="left",
            )

            self.df = self.df.merge(
                right=coord_runner[["X", "Y", "Z"]].rename(
                    columns={"X": "X_Node2", "Y": "Y_Node2", "Z": "Z_Node2"}
                ),
                left_on="Node2",
                right_index=True,
                how="left",
            )

        else:
            print("<<1D element>> and << coordinates.csv >> DataFrames are not loaded")
