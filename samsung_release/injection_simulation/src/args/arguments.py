from typing import NamedTuple

class Args(NamedTuple):
    GPU: int = 0
    NAME: str = 'no_name'
    CURRICULUM: bool = False

    @classmethod
    def from_parser(cls):
        try:
            import argparse
            _parser = argparse.ArgumentParser()
            _parser.add_argument("-g", "--gpu", dest="gpu", action="store", choices=["0","1","2","3"], required=True)
            _parser.add_argument("-name", dest="name", action='store', required=True)
            _parser.add_argument("-cur", "--curriculum", dest="curriculum", action="store_true")
            _args = _parser.parse_args()
            return Args(
                GPU=int(_args.gpu), 
                NAME=_args.name,
                CURRICULUM=_args.curriculum, 
                )
        except:
            return Args()
