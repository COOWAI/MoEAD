"""Safe restricted unpickler for NAVSIM compressed MetricCache files with NumPy 1.x/2.x compatibility."""
from __future__ import annotations

import importlib
import pickle

ALLOWED_GLOBALS = {
    tuple(x.split(":", 1))
    for x in """navsim.planning.metric_caching.metric_cache:MetricCache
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
nuplan.common.maps.maps_datatypes:SemanticMapLayer""".splitlines()
}

NUMPY_ALIASES = {
    ("numpy.core.multiarray", "scalar"): ("numpy._core.multiarray", "scalar"),
    ("numpy.core.numeric", "_frombuffer"): ("numpy._core.numeric", "_frombuffer"),
}


class MetricUnpickler(pickle.Unpickler):
    """Allowlisted unpickler preventing arbitrary code execution when loading NAVSIM metric caches."""

    def find_class(self, module: str, name: str):
        original = (module, name)
        module, name = NUMPY_ALIASES.get(original, original)
        if (module, name) not in ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"Unexpected metric cache class: {module}.{name}")
        try:
            return getattr(importlib.import_module(module), name)
        except ModuleNotFoundError:
            if original not in NUMPY_ALIASES:
                raise
            return getattr(importlib.import_module(original[0]), original[1])

    def persistent_load(self, pid):
        raise pickle.UnpicklingError("Persistent cache references are forbidden")
