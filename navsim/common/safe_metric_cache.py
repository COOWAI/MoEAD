"""Read the statically audited NAVSIM v1 metric cache with exact hashes/classes."""
from functools import lru_cache
from navsim.common.file_io import release_file_cache
from pathlib import Path
import hashlib, importlib, io, json, lzma, os, pickle

AUDIT_SHA256="2f7570365065e8b0c5b1c9fb2cb9e899f7070f668ba1b6081f22dc49d2daa7db"
ALLOWED=set(tuple(x.split(':',1)) for x in """navsim.planning.metric_caching.metric_cache:MetricCache
pathlib:PosixPath
nuplan.planning.simulation.trajectory.interpolated_trajectory:InterpolatedTrajectory
nuplan.common.actor_state.ego_state:EgoState
nuplan.common.actor_state.car_footprint:CarFootprint
nuplan.common.actor_state.state_representation:StateSE2
numpy._core.multiarray:scalar
numpy:dtype
nuplan.common.actor_state.vehicle_parameters:VehicleParameters
nuplan.common.actor_state.state_representation:TimePoint
nuplan.common.actor_state.dynamic_car_state:DynamicCarState
nuplan.common.actor_state.state_representation:StateVector2D
numpy._core.numeric:_frombuffer
navsim.planning.simulation.planner.pdm_planner.observation.pdm_observation:PDMObservation
navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map:PDMOccupancyMap
shapely.io:from_wkb
nuplan.common.actor_state.agent:Agent
nuplan.common.actor_state.scene_object:SceneObjectMetadata
nuplan.common.actor_state.tracked_objects_types:TrackedObjectType
nuplan.common.actor_state.oriented_box:OrientedBox
nuplan.common.actor_state.static_object:StaticObject
navsim.planning.simulation.planner.pdm_planner.utils.pdm_path:PDMPath
navsim.planning.simulation.planner.pdm_planner.observation.pdm_occupancy_map:PDMDrivableMap
nuplan.common.maps.maps_datatypes:SemanticMapLayer""".splitlines())

class RestrictedMetricUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if (module,name) not in ALLOWED:
            raise pickle.UnpicklingError(f"Unapproved cache class: {module}.{name}")
        try:
            target = importlib.import_module(module)
        except ModuleNotFoundError:
            compatibility = {"numpy._core.multiarray": "numpy.core.multiarray",
                             "numpy._core.numeric": "numpy.core.numeric"}
            fallback = compatibility.get(module)
            if fallback is None:
                raise
            target = importlib.import_module(fallback)
        return getattr(target,name)
    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent pickle references are forbidden")

@lru_cache(maxsize=1)
def _manifest():
    default=Path(__file__).resolve().parents[2]/'benchmarks/navsim_v1/globals_audit.json'
    path=Path(os.environ.get('DD_METRIC_CACHE_AUDIT', default))
    payload=path.read_bytes()
    if hashlib.sha256(payload).hexdigest()!=AUDIT_SHA256:
        raise ValueError("Static cache audit changed; inspect and pin its new SHA256 before use")
    data=json.loads(payload)
    if data['parse_errors'] or data['unexpected_global_file_count'] or data['files']!=12146:
        raise ValueError("Cache static audit did not pass")
    return data

def load_metric_cache(path):
    audit=_manifest(); source=Path(audit['source_cache']).resolve()
    resolved=Path(path).resolve()
    key=str(resolved.relative_to(source))
    encoded=resolved.read_bytes()
    release_file_cache(resolved)
    if hashlib.sha256(encoded).hexdigest()!=audit['compressed_file_sha256'].get(key):
        raise ValueError(f"Metric cache SHA256 mismatch: {key}")
    return RestrictedMetricUnpickler(io.BytesIO(lzma.decompress(encoded))).load()
