"""Boreal-solar Mojo kernels — Python extension ``boreal_solar_kernels``."""

from std.os import abort
from std.python import PythonObject
from std.python.bindings import PythonModuleBuilder

from boreal_solar_kernel_parts.events import solar_events_f32, solar_events_f64
from boreal_solar_kernel_parts.position import solar_position_f32, solar_position_f64


@export
def PyInit_boreal_solar_kernels() abi("C") -> PythonObject:
    try:
        var m = PythonModuleBuilder("boreal_solar_kernels")
        m.def_function[solar_position_f32]("solar_position_f32")
        m.def_function[solar_position_f64]("solar_position_f64")
        m.def_function[solar_events_f32]("solar_events_f32")
        m.def_function[solar_events_f64]("solar_events_f64")
        return m.finalize()
    except e:
        abort(String("boreal_solar_kernels init failed: ", e))
