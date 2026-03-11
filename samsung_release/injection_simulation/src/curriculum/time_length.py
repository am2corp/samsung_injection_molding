def get_cut_size(
    epoch: int,
    max_warmup_epochs: int = 10,
    step_size: int = 10,
    max_size: int = 40,
) -> int:
    
    if epoch <= max_warmup_epochs:
        cut = max_size
    else:
        epoch = epoch - max_warmup_epochs
        cut = epoch // step_size + 1
        cut = max(2, cut)
    
    return cut
