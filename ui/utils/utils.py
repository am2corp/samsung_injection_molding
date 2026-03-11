import psutil
import GPUtil
from simple_term_menu import TerminalMenu
from rich.console import Console
from contextlib import contextmanager
from time import perf_counter

from pathlib import Path
from glob import glob

import typing as tp

import os

#%%
def print_welcome_page():
    os.system('cls' if os.name == 'nt' else 'clear')

    print("HW Status - start")
    show_hw_usage()

#%%
def show_hw_usage():

    mem_info = psutil.virtual_memory()
    print(">>CPU<<")
    print(f"  RAM Used: {mem_info.used / (1024**3):.2f} GB")
    print(f"  RAM Free: {mem_info.available / (1024**3):.2f} GB")
    print(f"  RAM Total: {mem_info.total / (1024**3):.2f} GB")
    print(f"  RAM Usage Percentage: {mem_info.percent:.2f}%")
    print(">>GPU<<")
    gpu = GPUtil.getGPUs()[0]
    print(f"  GPU: {gpu.name}")
    print(f"  Memory Used: {gpu.memoryUsed/1024:.2f} GB")
    print(f"  Memory Total: {gpu.memoryTotal/1024:.2f} GB")
    print(f"  Memory Free: {gpu.memoryFree/1024:.2f} GB")
    print(f"  Memory Usage Percentage: {(gpu.memoryUsed/gpu.memoryTotal) * 100:.2f}%")
    # print(f"  Load: {gpu.load * 100:.1f}%\n")
    print("")

#%%
def load_data_paths(data_dir: str) -> tp.List[str]:
    
    path_list = glob((data_dir / "**/").as_posix())

    validate_sample_paths = sorted([p for p in path_list if "MoldFlow" in p])
    inference_sample_paths = sorted([p for p in path_list if not "MoldFlow" in p])

    # names = [Path(p).name for p in inference_sample_paths + validate_sample_paths]
    
    path_list = inference_sample_paths + validate_sample_paths

    return path_list

#%%
def select_input_sample(names: tp.List[str]) -> str:

    names = names + ['Reload','Exit']

    terminal_menu_names = TerminalMenu(names)
    sample_idx = terminal_menu_names.show()
    sample_name = names[sample_idx]

    return sample_name

# %%
def select_target() -> tp.Tuple[str]:

    target_names = [
                    '(CoverRear) Fill Time','(CoverRear) Flow Front Temp.','(CoverRear) Clamp Force',
                    '(Phone) Fill Time', '(Phone) Deflection','Back']

    terminal_menu_target = TerminalMenu(target_names,
                                        multi_select=True,
                                        show_multi_select_hint=True)
    target_selected = terminal_menu_target.show()

    target_selected = terminal_menu_target.chosen_menu_entries

    return target_selected

#%%
@contextmanager
def timer(message="Working",use_tqdm=False):

    console = Console()

    start = perf_counter()
    if use_tqdm:
        with console.capture() as capture:
            # Anything before yield runs *on entering* the block
            yield
            # Anything after yield runs *after the block finishes*
    else:
        with console.status(f"[bold green]{message}", spinner='dots') as status:
            # Anything before yield runs *on entering* the block
            yield
            # Anything after yield runs *after the block finishes*
    elapsed = perf_counter() - start
    console.log(f"[bold blue]{message}[/bold blue] finished in [yellow]{elapsed:.2f} s[/yellow]")
