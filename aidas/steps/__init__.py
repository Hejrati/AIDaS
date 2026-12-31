"""Processing steps, imported individually when requested."""

from importlib import import_module

_FRAME_MODULES = {
    "PreAnalysisFrame": "pre_analysis",
    "Step1Frame": "step1_resize_raw",
    "Step2Frame": "step2_annotate",
    "Step3Frame": "step3_flatten",
    "Step5Frame": "step5_compile",
}
__all__ = list(_FRAME_MODULES)


def __getattr__(name: str) -> type:
    """Load and cache a frame only when its public name is first requested."""
    module_name = _FRAME_MODULES.get(name)
    if module_name is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    frame = getattr(import_module(f".{module_name}", __name__), name)
    globals()[name] = frame
    return frame
