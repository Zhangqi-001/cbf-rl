"""Integration boundary only: the hardware adapter is supplied by the robot owner."""
from dataclasses import dataclass
from typing import Protocol
import numpy as np

@dataclass(frozen=True)
class LegalSensorFrame:
    timestamp_s: float
    state_xy_heading_speed: np.ndarray
    scan_ranges_m: np.ndarray
    scan_angles_rad: np.ndarray
    visible_tracks: tuple

@dataclass(frozen=True)
class VehicleCommand:
    acceleration_m_s2: float
    curvature_m_inv: float
    valid_until_s: float

class RobotAdapter(Protocol):
    def read_frame(self) -> LegalSensorFrame: ...
    def send_command(self,command: VehicleCommand) -> None: ...
    def emergency_stop(self,reason: str) -> None: ...

# Hardware timing, state estimation, actuator calibration and watchdog validation
# are not implemented by the simulator. No simulator truth belongs in this API.
