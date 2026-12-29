# type: ignore
from __future__ import annotations
import openvino._pyopenvino
import typing
"""
openvino.properties.mp submodule that simulates ov::mp
"""
__all__: list[str] = ['Parallelism', 'communication_backend', 'communication_buffer_size', 'communication_timeout_ms', 'parallelism']
class Parallelism:
    """
    Members:
    
      TENSOR : Every layer is split over all devices, which work on the same token together.
    
      PIPELINE : Consecutive groups of layers on consecutive devices. Not supported yet: compile_model rejects it.
    
      DATA : The whole model on every device, each serving its own requests. Not supported yet: compile_model rejects it.
    """
    DATA: typing.ClassVar[Parallelism]  # value = <Parallelism.DATA: 2>
    PIPELINE: typing.ClassVar[Parallelism]  # value = <Parallelism.PIPELINE: 1>
    TENSOR: typing.ClassVar[Parallelism]  # value = <Parallelism.TENSOR: 0>
    __members__: typing.ClassVar[dict[str, Parallelism]]  # value = {'TENSOR': <Parallelism.TENSOR: 0>, 'PIPELINE': <Parallelism.PIPELINE: 1>, 'DATA': <Parallelism.DATA: 2>}
    def __eq__(self, other: typing.Any) -> bool:
        ...
    def __ge__(self, other: typing.Any) -> bool:
        ...
    def __getstate__(self) -> int:
        ...
    def __gt__(self, other: typing.Any) -> bool:
        ...
    def __hash__(self) -> int:
        ...
    def __index__(self) -> int:
        ...
    def __init__(self, value: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __int__(self) -> int:
        ...
    def __le__(self, other: typing.Any) -> bool:
        ...
    def __lt__(self, other: typing.Any) -> bool:
        ...
    def __ne__(self, other: typing.Any) -> bool:
        ...
    def __repr__(self) -> str:
        ...
    def __setstate__(self, state: typing.SupportsInt | typing.SupportsIndex) -> None:
        ...
    def __str__(self) -> str:
        ...
    @property
    def name(self) -> str:
        ...
    @property
    def value(self) -> int:
        ...
@typing.overload
def communication_backend() -> str:
    ...
@typing.overload
def communication_backend(arg0: str) -> tuple[str, openvino._pyopenvino.OVAny]:
    ...
@typing.overload
def communication_buffer_size() -> str:
    ...
@typing.overload
def communication_buffer_size(arg0: typing.SupportsInt | typing.SupportsIndex) -> tuple[str, openvino._pyopenvino.OVAny]:
    ...
@typing.overload
def communication_timeout_ms() -> str:
    ...
@typing.overload
def communication_timeout_ms(arg0: typing.SupportsInt | typing.SupportsIndex) -> tuple[str, openvino._pyopenvino.OVAny]:
    ...
@typing.overload
def parallelism() -> str:
    ...
@typing.overload
def parallelism(arg0: Parallelism) -> tuple[str, openvino._pyopenvino.OVAny]:
    ...
