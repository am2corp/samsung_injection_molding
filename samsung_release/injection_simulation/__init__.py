# %% ----------------------------------------
from injection_simulation.src import data as base_data
from injection_simulation.src import optimize
from injection_simulation.src import train_utils
from injection_simulation.src import viz_utils
from injection_simulation.src.pkg_module_tuple.utils.Visualizer import VizualizerBase
from injection_simulation.src import ij_types as types
from injection_simulation.src import model as base_model
from injection_simulation.src.pkg_module_tuple import DataSet as base_dataset
from injection_simulation.src.pkg_module_tuple import RawData as base_rawdata

# %% ----------------------------------------
PARAMS_DIR = "/".join(__file__.split("/")[:-1] + ["params"])
MODEL_DIR = base_model.MODEL_DIR

MODEL_NAME_DICT = dict(
    temperature=dict(
        cover_rear="1119_cover_rear",
        # cover_rear = "1122_cover_rear_augment",
        stand="temp_stand_full14",
    ),
    filltime=dict(
        # cover_rear = "filltime_cover_rear_final_best",
        cover_rear="03_filltime_cover_rear_distfeatures",
        stand="filltime_stand",
        phone="PhoneFillTime_25.12",
    ),
    flowfront=dict(cover_rear="flowfront_cover_rear"),
    deflection=dict(phone="PhoneDeflection_25.12"),
    clampforce=dict(cover_rear="CoverRearClampForce_25.12"),
)
# %% ----------------------------------------


def load_prams(model_name: str):
    import pickle

    with open(f"{PARAMS_DIR}/{model_name}.pkl", "rb") as frb:
        params = pickle.load(frb)
    if not isinstance(params, dict):
        params = params.unfreeze()
    return params


# %% ----------------------------------------
import typing_extensions as _tp
import argparse as _argparse
from pandas import DataFrame

T = _tp.TypeVar("T")
F = _tp.TypeVar("F")
CF = _tp.TypeVar("CF")
DF = _tp.TypeVar("DF")
FF = _tp.TypeVar("FF")

stT = _tp.TypeVar("stT")
stF = _tp.TypeVar("stF")
stCF = _tp.TypeVar("stCF")
stDF = _tp.TypeVar("stDF")
stFF = _tp.TypeVar("stFF")

cvT = _tp.TypeVar("cvT")
cvF = _tp.TypeVar("cvF")
cvCF = _tp.TypeVar("cvCF")
cvDF = _tp.TypeVar("cvDF")
cvFF = _tp.TypeVar("cvFF")

phT = _tp.TypeVar("phT")
phF = _tp.TypeVar("phF")
phCF = _tp.TypeVar("phCF")
phDF = _tp.TypeVar("phDF")
phFF = _tp.TypeVar("phFF")


class _Base(_tp.NamedTuple, _tp.Generic[T, F, CF, DF, FF]):
    temperature: T
    filltime: F
    clampforce: CF
    deflection: DF
    flowfront: FF

    def __getitem__(self, key: _tp.Union[str, int]) -> _tp.Union[T, F, CF, DF, FF]:
        if isinstance(key, str):
            _key = key.lower()
        elif isinstance(key, int):
            _key = self._fields[key]
        else:
            raise KeyError(f"{key} is not found.")
        return getattr(self, _key)


class _Category(
    _tp.NamedTuple,
    _tp.Generic[
        stT,
        stF,
        stCF,
        stDF,
        stFF,
        cvT,
        cvF,
        cvCF,
        cvDF,
        cvFF,
        phT,
        phF,
        phCF,
        phDF,
        phFF,
    ],
):
    stand: _Base[stT, stF, stCF, stDF, stFF]
    cover_rear: _Base[cvT, cvF, cvCF, cvDF, cvFF]
    phone: _Base[phT, phF, phCF, phDF, phFF]

    def __getitem__(self, key: _tp.Union[str, int]) -> _Base[
        stT | cvT | phT,
        stF | cvF | phF,
        stCF | cvCF | phCF,
        stDF | cvDF | phDF,
        stFF | cvFF | phFF,
    ]:
        if isinstance(key, str):
            _key = key.lower()
        elif isinstance(key, int):
            _key = self._fields[key]
        else:
            raise KeyError(f"{key} is not found.")
        return getattr(self, _key)


Model = _Category(
    stand=_Base(
        temperature=base_model.Predictor,
        filltime=base_model.FilltimePredictor,
        flowfront=None,
        clampforce=None,
        deflection=None,
    ),
    cover_rear=_Base(
        temperature=base_model.Predictor,
        filltime=base_model.FilltimePredictor,
        flowfront=base_model.FlowfrontPredictor,
        clampforce=base_model.ClampforcePredictor,
        deflection=None,
    ),
    phone=_Base(
        temperature=None,
        filltime=base_model.PhoneFilltimePredictor,
        flowfront=None,
        clampforce=None,
        deflection=base_model.PhoneDeflectionPredictor,
    ),
)


class _TempData(_tp.NamedTuple):
    use_elem_idx: bool

    def for_inference(
        self,
        sample_path: str,
        time_step: types.Array[float, types.Shape["time_step"]],
        valve_value: float = 240,
    ):
        return base_data.SampleData.for_inference(
            sample_path=sample_path,
            time_step=time_step,
            valve_value=valve_value,
            use_elem_idx=self.use_elem_idx,
        )

    def for_train(
        self,
        sample_path: str,
        num_of_time_step: int,
        node_subsample_size: _tp.Optional[int] = 30000,
        valve_value: float = 240,
    ):
        return base_data.SampleData.for_train(
            sample_path=sample_path,
            num_of_time_step=num_of_time_step,
            node_subsample_size=node_subsample_size,
            valve_value=valve_value,
            use_elem_idx=self.use_elem_idx,
        )

    def load_position(self, sample_path: str):
        return base_data.SampleData.load_position(
            sample_path=sample_path, use_elem_idx=False
        )


class _FilltimeData(_tp.NamedTuple):
    category: _tp.Literal["stand", "cover_rear"]

    def for_inference(self, sample_path: str):
        return base_data.FilltimeSampleData.for_inference(
            sample_path=sample_path, category=self.category
        )

    def for_train(self, sample_path: str):
        return base_data.FilltimeSampleData.for_train(
            sample_path=sample_path, category=self.category
        )

    def for_train_from_dfs(
        self,
        df_xyz: DataFrame,
        df_meta: DataFrame,
        df_gate: DataFrame,
        df_vgc: DataFrame,
        df_runner: DataFrame,
        df_tempff: DataFrame,
        df_time: DataFrame,
    ):
        return base_data.FilltimeSampleData.for_train_from_dfs(
            df_xyz=df_xyz,
            df_meta=df_meta,
            df_gate=df_gate,
            df_vgc=df_vgc,
            df_runner=df_runner,
            df_tempff=df_tempff,
            df_time=df_time,
            category=self.category
        )

    def for_inference_from_dfs(
        self,
        df_xyz: DataFrame,
        df_meta: DataFrame,
        df_gate: DataFrame,
        df_vgc: DataFrame,
        df_runner: DataFrame,
    ):
        return base_data.FilltimeSampleData.for_inference_from_dfs(
            df_xyz=df_xyz,
            df_meta=df_meta,
            df_gate=df_gate,
            df_vgc=df_vgc,
            df_runner=df_runner,
            category=self.category,
        )


    def load_position(self, sample_path: str):
        return base_data.FilltimeSampleData.load_position(sample_path=sample_path)


class _FlowfrontData(_tp.NamedTuple):
    category: _tp.Literal["cover_rear"]

    def for_inference(self, sample_path: str):
        return base_data.FlowfrontSampleData.for_inference(
            sample_path=sample_path, category=self.category
        )

    def for_train(self, sample_path: str):
        return base_data.FlowfrontSampleData.for_train(
            sample_path=sample_path, category=self.category
        )

    def for_train_from_dfs(
        self,
        df_xyz: DataFrame,
        df_meta: DataFrame,
        df_gate: DataFrame,
        df_vgc: DataFrame,
        df_runner: DataFrame,
        df_tempff: DataFrame,
    ):
        return base_data.FlowfrontSampleData.for_train_from_dfs(
            df_xyz=df_xyz,
            df_meta=df_meta,
            df_gate=df_gate,
            df_vgc=df_vgc,
            df_runner=df_runner,
            df_tempff=df_tempff,
            category=self.category
        )

    def for_inference_from_dfs(
        self,
        df_xyz: DataFrame,
        df_meta: DataFrame,
        df_gate: DataFrame,
        df_vgc: DataFrame,
        df_runner: DataFrame,
    ):
        return base_data.FlowfrontSampleData.for_inference_from_dfs(
            df_xyz=df_xyz,
            df_meta=df_meta,
            df_gate=df_gate,
            df_vgc=df_vgc,
            df_runner=df_runner,
            category=self.category,
        )

    def load_position(self, sample_path: str):
        return base_data.FlowfrontSampleData.load_position(sample_path=sample_path)


class _PhoneFilltimeData:
    def for_inference(self, sample_path: str):
        return base_dataset.DataSetPhoneFillTimeFull.from_sample_dir(
            sample_path, load_filltime=False, load_gates=False,
        )

    def for_train(self, sample_path: str):
        return base_dataset.DataSetPhoneFillTimeFull.from_sample_dir(
            sample_path, load_filltime=True, load_gates=False,
        )

    def for_inference_with_gates(self, sample_path: str):
        return base_dataset.DataSetPhoneFillTimeFull.from_sample_dir(
            sample_path, load_filltime=False, load_gates=True,
        )

    def for_train_with_gates(self, sample_path: str):
        return base_dataset.DataSetPhoneFillTimeFull.from_sample_dir(
            sample_path, load_filltime=True, load_gates=True
        )

    def for_inference_from_dfs(
        self,
        coordinates: DataFrame,
        edges: DataFrame,
        properties: DataFrame,
        runner_element: DataFrame,
        tcode_runner: DataFrame,
        gates: DataFrame = None,
    ):
        raw_data = base_rawdata.RawDataForPhoneFillTime.from_dfs(
            coordinates=coordinates,
            edges=edges,
            properties=properties,
            runner_element=runner_element,
            tcode_runner=tcode_runner,
            gates=gates,
            filltime=None,
        )

        return base_dataset.DataSetPhoneFillTimeFull.from_rawdata(raw_data=raw_data)

    def for_train_from_dfs(
        self,
        coordinates: DataFrame,
        edges: DataFrame,
        properties: DataFrame,
        runner_element: DataFrame,
        tcode_runner: DataFrame,
        filltime: DataFrame,
        gates: DataFrame = None,
    ):

        raw_data = base_rawdata.RawDataForPhoneFillTime.from_dfs(
            coordinates=coordinates,
            edges=edges,
            properties=properties,
            runner_element=runner_element,
            tcode_runner=tcode_runner,
            gates=gates,
            filltime=filltime,
        )

        return base_dataset.DataSetPhoneFillTimeFull.from_rawdata(raw_data=raw_data)


class _ClampforceData(_tp.NamedTuple):
    def for_inference(
        self,
        sample_path: str,
        xgb_params_json: str = f"{MODEL_DIR}/filltime_predict_xgb.json",
    ):
        """
        Inference is done by first predicting trigger filltime using xgboost.
        Xgboost setting:
            - XGBREgressor() with default setting
            - xgboost package version 3.1.2
        """

        return base_dataset.DataSetClampForceSeq.from_sample_dir_with_xgb_trigger(
            sample_dir=sample_path,
            xgb_params_json=xgb_params_json,
            load_clampforce=False,
        )

    def for_train(self, sample_path: str):
        return base_dataset.DataSetClampForceSeq.from_sample_dir(
            sample_path, load_clampforce=True
        )

    def for_validation(
        self,
        sample_path: str,
        xgb_params_json: str = f"{MODEL_DIR}/filltime_predict_xgb.json",
    ):
        return base_dataset.DataSetClampForceSeq.from_sample_dir_with_xgb_trigger(
            sample_dir=sample_path,
            xgb_params_json=xgb_params_json,
            load_clampforce=True,
        )

    def for_inference_from_dfs(
        self,
        coordinates: DataFrame,
        gates: DataFrame,
        vgc: DataFrame,
        edges: DataFrame,
        properties: DataFrame,
        pack_holding: DataFrame,
        runner: DataFrame = None,
        xgb_params_json: str = f"{MODEL_DIR}/filltime_predict_xgb.json",
    ):

        valve_data = base_dataset.DataSetValveTrigger.from_dfs(
            coordinates=coordinates,
            gates=gates,
            vgc=vgc,
            properties=properties,
            filltime=None,
        )
        trigger_ft: DataFrame = base_dataset.DataSetClampForceSeq.preprocess_trigger_ft(
            valve_data=valve_data, xgb_params_json=xgb_params_json
        )
        raw_data = base_rawdata.RawDataForClampForce.from_dfs(
            coordinates=coordinates,
            gates=gates,
            vgc=vgc,
            properties=properties,
            edges=edges,
            pack_holding=pack_holding,
            runner=runner,
            clampforce=None,
            filltime=trigger_ft,
        )

        return base_dataset.DataSetClampForceSeq.from_rawdata(raw_data=raw_data)

    def for_train_from_dfs(
        self,
        coordinates: DataFrame,
        gates: DataFrame,
        vgc: DataFrame,
        edges: DataFrame,
        properties: DataFrame,
        pack_holding: DataFrame,
        clampforce: DataFrame,
        filltime: DataFrame,
        runner: DataFrame = None,
    ):

        raw_data = base_rawdata.RawDataForClampForce.from_dfs(
            coordinates=coordinates,
            gates=gates,
            vgc=vgc,
            properties=properties,
            edges=edges,
            pack_holding=pack_holding,
            runner=runner,
            clampforce=clampforce,
            filltime=filltime,
        )

        return base_dataset.DataSetClampForceSeq.from_rawdata(raw_data=raw_data)

    def for_validation_from_dfs(
        self,
        coordinates: DataFrame,
        gates: DataFrame,
        vgc: DataFrame,
        edges: DataFrame,
        properties: DataFrame,
        pack_holding: DataFrame,
        clampforce: DataFrame,
        runner: DataFrame = None,
        xgb_params_json: str = f"{MODEL_DIR}/filltime_predict_xgb.json",
    ):
        valve_data = base_dataset.DataSetValveTrigger.from_dfs(
            coordinates=coordinates,
            gates=gates,
            vgc=vgc,
            properties=properties,
            filltime=None,
        )
        tigger_ft: DataFrame = base_dataset.DataSetClampForceSeq.preprocess_trigger_ft(
            valve_data=valve_data, xgb_params_json=xgb_params_json
        )
        raw_data = base_rawdata.RawDataForClampForce.from_dfs(
            coordinates=coordinates,
            gates=gates,
            vgc=vgc,
            properties=properties,
            edges=edges,
            pack_holding=pack_holding,
            runner=runner,
            clampforce=clampforce,
            filltime=tigger_ft,
        )

        return base_dataset.DataSetClampForceSeq.from_rawdata(raw_data=raw_data)


class _DeflectionData(_tp.NamedTuple):
    def for_inference(self, sample_path: str):
        return base_dataset.DataSetPhoneDeflection.from_sample_dir(
            sample_path, load_deflection=False
        )

    def for_train(self, sample_path: str):
        return base_dataset.DataSetPhoneDeflection.from_sample_dir(
            sample_path, load_deflection=True
        )

    def for_inference_from_dfs(
        self,
        coordinates: DataFrame,
        edges: DataFrame,
        properties: DataFrame,
        runner_element: DataFrame,
        pack_holding: DataFrame,
        tcode_runner: DataFrame,
    ):

        raw_data = base_rawdata.RawDataForPhoneDeflection.from_dfs(
            coordinates=coordinates,
            edges=edges,
            properties=properties,
            runner_element=runner_element,
            tcode_runner=tcode_runner,
            pack_holding=pack_holding,
            deflection=None,
        )

        return base_dataset.DataSetPhoneDeflection.from_rawdata(raw_data=raw_data)

    def for_train_from_dfs(
        self,
        coordinates: DataFrame,
        edges: DataFrame,
        properties: DataFrame,
        runner_element: DataFrame,
        pack_holding: DataFrame,
        tcode_runner: DataFrame,
        deflection: DataFrame,
    ):

        raw_data = base_rawdata.RawDataForPhoneDeflection.from_dfs(
            coordinates=coordinates,
            edges=edges,
            properties=properties,
            runner_element=runner_element,
            tcode_runner=tcode_runner,
            pack_holding=pack_holding,
            deflection=deflection,
        )

        return base_dataset.DataSetPhoneDeflection.from_rawdata(raw_data=raw_data)


Data = _Category(
    stand=_Base(
        temperature=_TempData(use_elem_idx=False),
        filltime=_FilltimeData(category="stand"),
        flowfront=None,
        clampforce=None,
        deflection=None,
    ),
    cover_rear=_Base(
        temperature=_TempData(use_elem_idx=True),
        filltime=_FilltimeData(category="cover_rear"),
        flowfront=_FlowfrontData(category="cover_rear"),
        clampforce=_ClampforceData(),
        deflection=None,
    ),
    phone=_Base(
        temperature=None,
        filltime=_PhoneFilltimeData(),
        flowfront=None,
        clampforce=None,
        deflection=_DeflectionData(),
    ),
)


# %% ----------------------------------------
class _Args(_tp.NamedTuple):
    geometry: _tp.Literal["cover_rear", "stand"]
    pred_value: _tp.Literal["temperature", "filltime"]
    input_dir: str
    output_dir: str
    duration: float = 10
    num_step: int = 50
    trigger_threshold: float = 300
    temperature_scale: float = 0.01
    params_dir: _tp.Optional[str] = None
    model_dir: _tp.Optional[str] = None


def get_args(**kwargs):
    if len(kwargs) > 0:
        return _Args(**kwargs)

    parser = _argparse.ArgumentParser()
    parser.add_argument(
        "-g",
        "--geometry",
        dest="geometry",
        action="store",
        choices=["cover_rear", "stand"],
        required=True,
    )
    parser.add_argument(
        "-p",
        "--pred_value",
        dest="pred_value",
        action="store",
        choices=["temperature", "filltime"],
        required=True,
    )
    parser.add_argument(
        "-i", "--input_dir", dest="input_dir", action="store", required=True
    )
    parser.add_argument(
        "-o", "--output_dir", dest="output_dir", action="store", required=True
    )
    parser.add_argument("--duration", dest="duration", action="store", default=10)
    parser.add_argument("--num_step", dest="num_step", action="store", default=50)
    parser.add_argument(
        "--trigger_threshold", dest="trigger_threshold", action="store", default=300
    )
    parser.add_argument(
        "--temperature_scale", dest="temperature_scale", action="store", default=0.01
    )
    parser.add_argument(
        "--params_dir", dest="params_dir", action="store", default="None"
    )
    parser.add_argument("--model_dir", dest="model_dir", action="store", default="None")

    args: _Args = parser.parse_args()

    return _Args(
        geometry=args.geometry,
        pred_value=args.pred_value,
        input_dir=args.input_dir.strip().rstrip("/"),
        output_dir=args.output_dir.strip().rstrip("/"),
        duration=float(args.duration),
        num_step=int(args.num_step),
        trigger_threshold=float(args.trigger_threshold),
        temperature_scale=float(args.temperature_scale),
        params_dir=None if args.params_dir == "None" else args.params_dir,
        model_dir=None if args.model_dir == "None" else args.model_dir,
    )
