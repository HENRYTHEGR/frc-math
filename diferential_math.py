"""
The math to drive a arm to a theta and length with 2 motors on a diferential drive
"""
import math
from enum import Enum


class ArmSetpoint:
    def __init__(self, length: float, angle: float):
        self.length = length  # m (arm length)
        self.angle = angle  # radians, robot frame (0 = +x)

class ArmState(Enum):
    SCORING =  ArmSetpoint(1.0, math.radians(45))  # Example scoring position
    STOWED = ArmSetpoint(0.5, math.radians(90))  # Example stowed position
    INTAKE = ArmSetpoint(0.75, math.radians(-30))  # Example intake position

class MotorOutput:
    def __init__(self, length_rotations: float, pivot_rotations: float):
        self.length_rotations = length_rotations  # Rotations for the length motor
        self.pivot_rotations = pivot_rotations  # Rotations for the pivot motor
    def get_output(self) -> dict:
        return {"length_rotations": self.length_rotations, "pivot_rotations": self.pivot_rotations}

    def to_differential(self) -> tuple[float, float]:
        """Convert pivot/length rotations into the two real motor rotations (A, B).

        The differential mixes the motors:  pivot = (A + B) / 2,  spool = (A - B) / 2.
        Solving those for A and B gives:    A = pivot + spool,    B = pivot - spool.
        """
        motor_a = self.pivot_rotations + self.length_rotations
        motor_b = self.pivot_rotations - self.length_rotations
        return motor_a, motor_b
    

class ArmProperties:
    """Represents the state of a robotic arm with a specific length and angle."""

    def __init__(self, length_bounds: list[float], angle_bounds: list[float], angle_gear_ratio: float, length_gear_ratio: float, num_stages: int, spool_radius: float):
        self.length_range = length_bounds  # m (arm length)
        self.angle_range = angle_bounds  # radians, robot frame (0 = +x)
        self.angle_ratio = angle_gear_ratio  # ratio of angle to length
        self.length_ratio = length_gear_ratio  # ratio of length to angle
        self.num_stages = num_stages
        self.spool_radius = spool_radius

    def get_state(self) -> dict:
        return {"length": self.length_range, "angle": self.angle_range}
    
    def in_bounds(self, length: float, angle: float) -> bool:
        """Check if the given length and angle are within the specified bounds."""
        return (self.length_range[0] <= length <= self.length_range[1] and
                self.angle_range[0] <= angle <= self.angle_range[1])
    
class Arm:
    def __init__(self, properties: ArmProperties):
        self.properties = properties
    def solve(self, state: ArmState) -> MotorOutput:
        if not self.properties.in_bounds(state.value.length, state.value.angle):
            raise ValueError("Desired length or angle is out of bounds.")

        # angle is in radians, so one arm revolution is 2*pi (not 360)
        pivotRotation =( state.value.angle - self.properties.angle_range[0] ) / (2 * math.pi) * self.properties.angle_ratio
        lengthRotations = (state.value.length - self.properties.length_range[0]) / (2 * math.pi*self.properties.spool_radius*self.properties.num_stages) * self.properties.length_ratio
        return MotorOutput(lengthRotations, pivotRotation)


    def state_based_solve(self, desired_state: list[ArmState]) -> list[MotorOutput]:
        """Safe way to go. Initial -> INTERMEDIATE SUPPLIED STATES -> FINAL STATE. This is to avoid collisions with the robot and field elements."""
        outputs = []
        for state in desired_state:
            output = self.solve(state)
            outputs.append(output)
        return outputs

