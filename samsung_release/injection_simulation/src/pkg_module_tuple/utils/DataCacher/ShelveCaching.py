#%%
import shelve
import typing as tp

from tqdm import tqdm

"""
    Shelve db format:

    {
        "METADATA": {...},
        "sample_1": data,
        ...
        "sample_n": data,
    }

"""

#%%
def load_from_cached_data(
        keys: tp.List[str],
        cached_file_path:str 
) -> tp.Dict[str,tp.Any]:
    
    if cached_file_path[-3:] == '.db':
        cached_file_path = cached_file_path[:-3]

    data = dict()

    with shelve.open(cached_file_path) as db:

        for key in tqdm(keys):

            try:
                data[key] = db[key]

            except:
                print(f"Unavailable \'{key}\' in shelve. SKipping...")

    return data


#%%
def save_data(
        data: tp.Dict[str, tp.Any],
        cached_file_path:str 
) -> None:
    
    if cached_file_path[-3:] == '.db':
        cached_file_path = cached_file_path[:-3]

    with shelve.open(cached_file_path) as db:

        keys = list()

        for key,value in tqdm(data.items()):
            db[key] = value
            
            keys.append(key)

        db['METADATA'] = dict(KEYS=keys)

#%%