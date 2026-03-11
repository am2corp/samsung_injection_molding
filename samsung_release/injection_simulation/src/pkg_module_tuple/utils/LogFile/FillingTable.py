#%%
import warnings

from typing import List, Tuple, Any

import re
import pandas as pd

#%%
class FillingTable():
    
    def __init__(self,
                log_file_path: str):
        
        with open(file=log_file_path,mode='r',encoding='EUC-KR') as file:
            self.lines = file.readlines()

    def get_table_indices(self,
                            lines: List[Any]
                            ) -> Tuple[int,int]:

        i_start, i_end = None, None

        for i,l in enumerate(lines):
            if 'Filling phase: ' in l[:20]:
                i_start = i
            if 'Execution time in Filling Phase' in l:
                i_end = i
            if 'Filling phase results summary' in l and i_end is None: # Modif.
                i_end = i

        i_start = i_start + 7 # Skip table header
        i_end = i_end -2 # Skip run-time information lines

        return i_start, i_end

    def line_to_row(self,
                    line: List[str]
                    ) -> List[Any]:

        line = line.split(sep='|')
        line.remove('') if '' in line else None # Modif.
        line.remove('\n') if '\n' in line else None # Modif.

        row = [None,None, None, None, None, None, None]

        if len(line) == 3:
            # Gate information
            time = float(line[0].strip())
            volume = float(line[1].strip())
            status = line[2]
            gate_name = re.search('"(.*)"', status).group(1)
            gate_status = status.split(' ')[-1][:-1]
            gate_status = 1 if 'open' in gate_status else -1
            row = [time,volume, None, None, None, gate_name, gate_status]

        elif len(line) == 6:
            row = '*'.join(line).replace(' ','').split('*')
            row[:-1] = [float(x) for x in row[:-1]]
            row.append(None)

        else:
            warnings.warn(f"Unexpected line in Fill Time table log: {line}")

        return row
        
    def to_dataframe(self) -> pd.DataFrame:

        i_start, i_end = self.get_table_indices(self.lines)
        table_lines = self.lines[i_start:i_end]

        rows = list()
        for line in table_lines: # Warning message inlcuded inside the tables
            if line[0] != '|':
                continue
            if line[:2] == '|-':
                continue
            rows.append(self.line_to_row(line))

        df = pd.DataFrame(rows,columns=['Time', 'Volum', 'Pressure', 'ClampForce', 'FlowRate','Status','GateStatus'])
        df.dropna(axis=0,how='all',inplace=True)       
        df.sort_values(by='Time',inplace=True)
        return df