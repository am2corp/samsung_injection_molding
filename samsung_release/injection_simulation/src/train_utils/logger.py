import logging

Logger = logging.Logger

def get_logger(
    name: str
) -> Logger:
    
    TrainLogger = logging.getLogger(name)
    TrainLogger.setLevel(logging.INFO)
    
    formatter = logging.Formatter('%(message)s')

    file_handler = logging.FileHandler('./log/{}.log'.format(name))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    TrainLogger.addHandler(file_handler)

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(logging.INFO)
    stream_handler.setFormatter(formatter)
    TrainLogger.addHandler(stream_handler)
    
    return TrainLogger