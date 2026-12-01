import pygame
import math


# NOTES FROM TUTORIAL Mn = nth modules position relative to (0,0) center robot w is in rads/s and v in m/s
# A single modules output is the vector v + w * the vector perpendicular to Mn 

# v is a vector which has [x, y]
# w is a scalar which has w
# mn is a vector which has [x,y] relative to 0,0

def rotate(v: list[float], theta: float) -> list[float]:
    # Rotate a 2D vector by theta radians (same convention as render_states)
    c, s = math.cos(theta), math.sin(theta)
    return [c * v[0] - s * v[1], s * v[0] + c * v[1]]

class ModuleState:
    def __init__(self, speed: float, angle: float):
        self.speed = speed  # m/s (wheel speed)
        self.angle = angle  # radians, robot frame (0 = +x, same convention as rotate)

    @classmethod
    def from_vector(cls, v: list[float]) -> "ModuleState":
        return cls(math.hypot(v[0], v[1]), math.atan2(v[1], v[0]))

    def to_vector(self) -> list[float]:
        return [self.speed * math.cos(self.angle), self.speed * math.sin(self.angle)]

    def get_state(self) -> dict:
        return {"speed": self.speed, "angle": self.angle}

class Module:
    def __init__(self, position: list[float]):
        self.position = position
    def get_normal_vector(self) -> list[float]:
        # Calculate the normal vector (perpendicular to the module's position)
        return [-self.position[1], self.position[0]]
    def solve(self, desired_v: list[float], desired_w: float) -> ModuleState:
        output_x = desired_v[0] + desired_w * self.get_normal_vector()[0]
        output_y = desired_v[1] + desired_w * self.get_normal_vector()[1]
        return ModuleState.from_vector([output_x, output_y])

MAX_MODULE_SPEED = 1.0  # m/s

class Swerve:
    def __init__(self, modules: list[Module]):
        self.modules = modules
        # Distance from the center to the farthest module
        self.farthest = max(math.hypot(*m.position) for m in modules)
    def solve(self, desired_v: list[float], desired_w: float) -> list[ModuleState]:
        # No module can exceed |v| + |w| * R (triangle inequality), so scaling
        # v and w by the same factor keeps every module under the max speed
        # while preserving the direction of travel and the turn-to-drive ratio.
        bound = math.hypot(*desired_v) + abs(desired_w) * self.farthest
        scalar = min(MAX_MODULE_SPEED / (bound + 1e-9), 1.0)
        v = [desired_v[0] * scalar, desired_v[1] * scalar]
        return [module.solve(v, desired_w * scalar) for module in self.modules]

    def render_states(self, screen, position_x: float, position_y: float, rotation: float, states: list[ModuleState]):
        points = []
        
        for module, state in zip(self.modules, states):
        
            # Calculate the module's position on the screen
            module_x = position_x + (math.cos(rotation) * module.position[0] - math.sin(rotation) * module.position[1]) * 50  # Scale for visibility
            module_y = position_y + (math.sin(rotation) * module.position[0] + math.cos(rotation) * module.position[1]) * 50  # Scale for visibility
          
            pygame.draw.circle(screen, "White", (int(module_x), int(module_y)), 10)  # Draw the module as a circle
          
            points.append((int(module_x), int(module_y)))
        
            # Draw the velocity vector (state is robot-frame, rotate into field frame)
            # Represents the direction the robot will go based on the modules output to make it more clear
            field_angle = state.angle + rotation
            end_x = module_x + state.speed * math.cos(field_angle) * 50  # Scale for visibility
            end_y = module_y + state.speed * math.sin(field_angle) * 50  # Scale for visibility
        
            pygame.draw.line(screen, "Red", (int(module_x), int(module_y)), (int(end_x), int(end_y)), 2)  # Draw the velocity vector
        
        if len(points) > 3:
            pygame.draw.polygon(screen, "Blue", points, width=2)  # Draw the polygon connecting the modules

    def calculate_omega(self, ModuleStates: list[ModuleState]) -> float:
        """
        Calculates robot angular velocity (omega) in radians/sec from swerve module states.
        """
        module_positions = [module.position for module in self.modules]
        module_velocities = [state.to_vector() for state in ModuleStates]
        
        n = len(module_positions)

        # 1. Find the centroid of the modules (handles asymmetric/off-center setups)
        cx = sum(x for x, y in module_positions) / n
        cy = sum(y for x, y in module_positions) / n

        # 2. Compute the least-squares angular velocity
        numerator = 0.0
        denominator = 0.0

        for (x, y), (vx, vy) in zip(module_positions, module_velocities):
            dx = x - cx
            dy = y - cy

            numerator += dx * vy - dy * vx
            denominator += dx**2 + dy**2

        return numerator / denominator

def draw_goal_velo(screen, vx: float, vy: float, position_x: float, position_y: float, rotation: float, w: float):
    # Draw the goal velocity as a line
    end_x = position_x + vx * 50  # Scale for visibility
    end_y = position_y + vy * 50  # Scale for visibility

    pygame.draw.line(screen, "Green", (int(position_x), int(position_y)), (int(end_x), int(end_y)), 2)  # Draw the goal velocity

    ### draw the angular velocity as a circular arc
    if w == 0:
        return
    radius = 30  # Radius of the arc
    # pygame.draw.arc measures angles counter-clockwise (y up), but our rotation is
    # clockwise on screen (y down), so flip the sign to get the on-screen heading.
    heading = -rotation
    ## w is in rads/s and currently max is 1.0; cap the sweep below a full circle
    sweep = min(abs(w) * 3, 2 * math.pi - 0.1)
    # pygame always draws start -> stop counter-clockwise, so start must be < stop
    if w > 0:  # clockwise on screen: arc trails behind the heading
        start_angle, end_angle = heading - sweep, heading
    else:      # counter-clockwise on screen
        start_angle, end_angle = heading, heading + sweep

    pygame.draw.arc(screen, "Yellow", pygame.Rect(position_x - radius, position_y - radius, radius * 2, radius * 2), start_angle, end_angle, 2)  # Draw the angular velocity arc

pygame.init()

screen = pygame.display.set_mode((1280, 720))
clock = pygame.time.Clock()

swerve = Swerve([Module([1, 1]), Module([-1, 1]), Module([-1, -1]), Module([1, -1]), Module([2,0])])
position_x = 640
position_y = 360
rotation = 0.0
velocity_scale = 2

running = True

while running:
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

    screen.fill("Purple")  # Fill the screen with black

    keys = pygame.key.get_pressed()
    desired_v = [0,0]
    w = 0.0
    if keys[pygame.K_LEFT]:
        w = -1.0
    if keys[pygame.K_RIGHT]:
        w = 1.0
    if keys[pygame.K_w]:
        desired_v[1] = -1.0
    if keys[pygame.K_s]:
        desired_v[1] = 1.0
    if keys[pygame.K_a]:
        desired_v[0] = -1.0
    if keys[pygame.K_d]:
        desired_v[0] = 1.0
    ## GETTING INPUTS ABOVE
    draw_goal_velo(screen, desired_v[0], desired_v[1], position_x, position_y, rotation, w)
    ### SOLVING TO RENDER BELOW
    # Field-oriented: rotate the field-frame input into the robot frame before solving
    robot_v = rotate(desired_v, -rotation)
    swerve_states = swerve.solve(robot_v, w)  # robot-frame module vectors

    swerve.render_states(screen, position_x, position_y, rotation, swerve_states)

    total_velo_out = [0,0, swerve.calculate_omega(swerve_states)]

    # Chassis velocity is the MEAN of module velocities, rotated back into the field frame
    for state in swerve_states:
        field_v = rotate(state.to_vector(), rotation)
        total_velo_out[0] += field_v[0] / len(swerve_states)
        total_velo_out[1] += field_v[1] / len(swerve_states)

    position_x += total_velo_out[0] * 50/60 * velocity_scale  # Scale for visibility
    position_y += total_velo_out[1] * 50/60 * velocity_scale  # Scale for visibility
    rotation += total_velo_out[2] / 60 * velocity_scale  # rads per second -> rads per frame (assuming 60 FPS) and then x 2 to make it a little faster




    pygame.display.flip()  # Update the display
    clock.tick(60)  # Limit the frame rate to 60 FPS