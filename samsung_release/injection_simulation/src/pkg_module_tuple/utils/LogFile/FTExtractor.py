# %%
import numpy as np
import pandas as pd
import typing as tp

def get_open_close_table(
    fillingtable: pd.DataFrame,
    vgc_names: pd.Series = None,
    max_ftime: int = 30,
) -> tp.Tuple[pd.DataFrame,pd.DataFrame]:

    ft_pivot = (
        fillingtable[["Time", "Status", "GateStatus"]]
        .groupby(by=["Status", "GateStatus"])
        .first()
        .reset_index()
    )
    ft_pivot = ft_pivot.pivot(columns="Time", values="GateStatus", index="Status")

    ft_pivot[max_ftime] = np.full(
        shape=(ft_pivot.shape[0], 1), fill_value=-1
    )  # add artificial closing time
    ft_pivot[0.0] = np.zeros(shape=(ft_pivot.shape[0], 1))
    ft_pivot: pd.DataFrame = ft_pivot[ft_pivot.columns.sort_values()]

    if isinstance(vgc_names, pd.Series):
        ft_pivot = ft_pivot.reindex(ft_pivot.index.union(vgc_names))
        ft_pivot.sort_index(inplace=True)

    ft_pivot = ft_pivot.fillna(0)

    open_time = ft_pivot.columns[np.argmax(ft_pivot == 1, axis=1)]
    close_time = ft_pivot.columns[np.argmax(ft_pivot == -1, axis=1)]

    oc_time = pd.DataFrame(
        {"Open": open_time, "Close": close_time}, index=ft_pivot.index
    )

    return ft_pivot, oc_time
