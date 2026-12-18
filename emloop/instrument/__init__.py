"""emloop.instrument: the only holder of the vendor client (autoscript_tem), the camera guard, offline replay.

Import ``emloop.instrument.autoscript_tem`` lazily (it imports the vendor client)."""
from .guard import CameraGuard, dose_key
from .replay import ReplayInstrument

__all__ = ["CameraGuard", "dose_key", "ReplayInstrument"]
