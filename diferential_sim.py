"""
Visualizer / physics sim for the differential arm in diferential_math.py

A differential couples the two motors:
    pivot input = (A + B) / 2   -> turns the arm
    spool input = (A - B) / 2   -> extends / retracts the stages

So the arm only does "pure" motion when the motors cooperate:
    A =  B  -> pure pivot
    A = -B  -> pure extension
    A alone -> BOTH pivot and extension (half of A goes to each)

What the *other* motor does when it isn't being commanded matters a lot:
    HOLD  -> it actively servos its position, so it acts like a wall.
             Driving only A then gives the 50/50 pivot+extend split above.
    COAST -> it produces no torque, so the load (gravity, the other motor)
             can BACKDRIVE it. Motion then goes wherever it's easiest.
    DEAD  -> like COAST but it also ignores setpoints (unplugged / brownout).

Controls
    Q / A      drive motor A  + / -
    W / S      drive motor B  + / -
    Up / Down  pivot  (both motors same direction)
    Rt / Left  extend (motors opposite directions)
    1 2 3      go to SCORING / STOWED / INTAKE (uses Arm.solve)
    4          run a state_based_solve sequence STOWED -> INTAKE -> STOWED -> SCORING
    Z / X      cycle motor A / B mode:  HOLD -> COAST -> DEAD
    G          toggle gravity        T  clear trail        R  reset
"""
import math
from collections import deque

import pygame

from diferential_math import Arm, ArmProperties, ArmState, MotorOutput

TAU = 2 * math.pi

# ---------------------------------------------------------------- arm config
PROPS = ArmProperties(
    length_bounds=[0.5, 1.2],
    angle_bounds=[math.radians(-45), math.radians(135)],
    angle_gear_ratio=50,   # motor rotations (of the pivot input) per arm rotation
    length_gear_ratio=5,   # motor rotations (of the spool input) per spool rotation
    num_stages=2,
    spool_radius=0.02,
)
arm = Arm(PROPS)

# ---------------------------------------------------------------- physics config
G = 9.81
BASE_MASS = 4.0          # kg, the pivoting base tube (length = min length)
EXT_MASS = 2.0           # kg, moving stages + end effector, lumped at the tip
ROTOR_INERTIA = 1e-4     # kg m^2 per motor (rotor + first gear)
STALL_TORQUE = 7.0       # Nm
FREE_SPEED = 600.0       # rad/s (~5700 rpm)
KT = STALL_TORQUE / 366  # Nm per amp (Kraken-ish)
COAST_FRICTION = 2e-4    # Nm per rad/s, motor bearing drag when coasting
PIVOT_FRICTION = 0.5     # Nm per rad/s at the arm
EXT_FRICTION = 5.0       # N per m/s on the slides

# ---------------------------------------------------------------- control config
KV = 0.05                # Nm per rad/s of velocity error
KP_POS = 20.0            # (rad/s) per rad of position error
MANUAL_SPEED = 100.0     # rad/s for the manual keys
SETPOINT_SPEED = 250.0   # rad/s max while chasing a setpoint

FPS = 60
SUBSTEPS = 20            # physics steps per frame (stiff controller, keep dt small)
DT = 1 / (FPS * SUBSTEPS)

# Jacobian: [theta_dot, L_dot] = J @ [a_dot, b_dot]   (motor shafts in rad/s)
K_PIV = 1 / (2 * PROPS.angle_ratio)
K_EXT = PROPS.spool_radius * PROPS.num_stages / (2 * PROPS.length_ratio)

HOLD, COAST, DEAD = "HOLD", "COAST", "DEAD"
MODES = [HOLD, COAST, DEAD]


# ---------------------------------------------------------------- kinematics
def motors_to_joints(a: float, b: float) -> tuple[float, float]:
    """Motor shaft angles (rad, 0 = arm at min angle & min length) -> (theta, length)."""
    theta = PROPS.angle_range[0] + K_PIV * (a + b)
    length = PROPS.length_range[0] + K_EXT * (a - b)
    return theta, length


def joints_to_motors(theta: float, length: float) -> tuple[float, float]:
    p = (theta - PROPS.angle_range[0]) / (2 * K_PIV)
    s = (length - PROPS.length_range[0]) / (2 * K_EXT)
    return p + s, p - s


def joint_vel_to_motor_vel(theta_d: float, length_d: float) -> tuple[float, float]:
    p = theta_d / (2 * K_PIV)
    s = length_d / (2 * K_EXT)
    return p + s, p - s


def motor_output_to_ab(out: MotorOutput) -> tuple[float, float]:
    """Arm.solve gives pivot/length rotations; MotorOutput.to_differential turns those into A/B.
    The sim works in radians, so convert from rotations."""
    a, b = out.to_differential()
    return a * TAU, b * TAU


# ---------------------------------------------------------------- motor
class Motor:
    def __init__(self, name: str, color):
        self.name = name
        self.color = color
        self.pos = 0.0          # rad
        self.vel = 0.0          # rad/s
        self.torque = 0.0       # Nm
        self.mode = HOLD
        self.hold_target = None
        self.status = "IDLE"
        self.commanded = False

    def available_torque(self, t: float) -> float:
        # simple DC motor torque/speed curve
        hi = min(STALL_TORQUE, STALL_TORQUE * (1 - self.vel / FREE_SPEED))
        lo = max(-STALL_TORQUE, -STALL_TORQUE * (1 + self.vel / FREE_SPEED))
        return max(lo, min(hi, t))

    def update(self, manual_vel, setpoint_pos):
        """manual_vel: rad/s or None.  setpoint_pos: rad or None."""
        if self.mode == DEAD:
            self.torque = -COAST_FRICTION * self.vel
            self.commanded = False
            self.status = "BACKDRIVEN" if abs(self.vel) > 2 else "DEAD"
            return

        target_vel = None
        if manual_vel is not None:
            self.hold_target = None
            target_vel = manual_vel
            self.status = "DRIVING"
        elif setpoint_pos is not None:
            self.hold_target = None
            err = setpoint_pos - self.pos
            target_vel = max(-SETPOINT_SPEED, min(SETPOINT_SPEED, KP_POS * err))
            self.status = "SETPOINT"
        elif self.mode == HOLD:
            if self.hold_target is None:
                self.hold_target = self.pos
            target_vel = KP_POS * (self.hold_target - self.pos)
            self.status = "HOLDING"
        else:  # COAST and nothing commanded
            self.hold_target = None
            self.status = "BACKDRIVEN" if abs(self.vel) > 2 else "COASTING"

        self.commanded = target_vel is not None
        if target_vel is None:
            self.torque = -COAST_FRICTION * self.vel
        else:
            self.torque = self.available_torque(KV * (target_vel - self.vel))


# ---------------------------------------------------------------- sim
class Sim:
    def __init__(self):
        self.a = Motor("A", (255, 120, 90))
        self.b = Motor("B", (90, 170, 255))
        self.gravity = True
        self.reset()

    def reset(self):
        self.a.pos, self.b.pos = motor_output_to_ab(arm.solve(ArmState.STOWED))
        self.a.vel = self.b.vel = 0.0
        for m in (self.a, self.b):
            m.hold_target = None
        self.setpoint = None            # (a, b) rad
        self.setpoint_state = None
        self.sequence = []              # list of (ArmState, (a, b))
        self.trail = deque(maxlen=900)
        self.at_stop = ""

    def go_to(self, state: ArmState):
        self.sequence = []
        self.setpoint_state = state
        self.setpoint = motor_output_to_ab(arm.solve(state))

    def run_sequence(self, states: list[ArmState]):
        outs = arm.state_based_solve(states)
        self.sequence = [(s, motor_output_to_ab(o)) for s, o in zip(states, outs)]
        self.setpoint_state, self.setpoint = self.sequence.pop(0)

    def cancel_setpoint(self):
        self.setpoint = None
        self.setpoint_state = None
        self.sequence = []

    def step(self, manual_a, manual_b):
        a, b = self.a, self.b
        sp_a = self.setpoint[0] if self.setpoint else None
        sp_b = self.setpoint[1] if self.setpoint else None
        a.update(manual_a, sp_a)
        b.update(manual_b, sp_b)

        theta, length = motors_to_joints(a.pos, b.pos)
        theta_d = K_PIV * (a.vel + b.vel)
        length_d = K_EXT * (a.vel - b.vel)

        # joint space mass + generalized forces
        i_piv = BASE_MASS * PROPS.length_range[0] ** 2 / 3 + EXT_MASS * length ** 2
        g = G if self.gravity else 0.0
        tau_piv = (-g * math.cos(theta) * (BASE_MASS * PROPS.length_range[0] / 2 + EXT_MASS * length)
                   - 2 * EXT_MASS * length * length_d * theta_d       # coriolis
                   - PIVOT_FRICTION * theta_d)
        f_ext = (-EXT_MASS * g * math.sin(theta)
                 + EXT_MASS * length * theta_d ** 2                   # centrifugal
                 - EXT_FRICTION * length_d)

        # map into motor space:  M_q = J^T M_j J + rotor,   Q = J^T F + tau_motor
        m11 = K_PIV ** 2 * i_piv + K_EXT ** 2 * EXT_MASS + ROTOR_INERTIA
        m22 = m11
        m12 = K_PIV ** 2 * i_piv - K_EXT ** 2 * EXT_MASS
        qa = K_PIV * tau_piv + K_EXT * f_ext + a.torque
        qb = K_PIV * tau_piv - K_EXT * f_ext + b.torque
        det = m11 * m22 - m12 * m12
        acc_a = (m22 * qa - m12 * qb) / det
        acc_b = (m11 * qb - m12 * qa) / det

        a.vel += acc_a * DT
        b.vel += acc_b * DT
        a.pos += a.vel * DT
        b.pos += b.vel * DT

        # hard stops live in joint space
        theta, length = motors_to_joints(a.pos, b.pos)
        theta_d = K_PIV * (a.vel + b.vel)
        length_d = K_EXT * (a.vel - b.vel)
        stops = []
        lo, hi = PROPS.angle_range
        if theta < lo or theta > hi:
            theta = min(max(theta, lo), hi)
            if (theta == lo and theta_d < 0) or (theta == hi and theta_d > 0):
                theta_d = 0.0
            stops.append("ANGLE")
        lo, hi = PROPS.length_range
        if length < lo or length > hi:
            length = min(max(length, lo), hi)
            if (length == lo and length_d < 0) or (length == hi and length_d > 0):
                length_d = 0.0
            stops.append("LENGTH")
        if stops:
            a.pos, b.pos = joints_to_motors(theta, length)
            a.vel, b.vel = joint_vel_to_motor_vel(theta_d, length_d)
        self.at_stop = " + ".join(stops)

        # advance setpoint sequence
        if self.setpoint and self.sequence:
            if (abs(self.setpoint[0] - a.pos) < 1.0 and abs(self.setpoint[1] - b.pos) < 1.0
                    and abs(a.vel) < 5 and abs(b.vel) < 5):
                self.setpoint_state, self.setpoint = self.sequence.pop(0)

    def joints(self):
        return motors_to_joints(self.a.pos, self.b.pos)


# ---------------------------------------------------------------- drawing
BG = (22, 24, 38)
PANEL = (34, 37, 56)
TEXT = (225, 228, 240)
DIM = (130, 135, 160)
GOOD = (110, 220, 140)
WARN = (255, 170, 60)
BAD = (255, 90, 90)
MODE_COLOR = {HOLD: GOOD, COAST: WARN, DEAD: (150, 150, 150)}
STATUS_COLOR = {"DRIVING": (255, 255, 255), "SETPOINT": (200, 160, 255), "HOLDING": GOOD,
                "COASTING": WARN, "BACKDRIVEN": BAD, "DEAD": (150, 150, 150), "IDLE": DIM}

PIVOT = (430, 430)
PX_PER_M = 240


def to_screen(theta, d):
    return PIVOT[0] + math.cos(theta) * d * PX_PER_M, PIVOT[1] - math.sin(theta) * d * PX_PER_M


def draw_bar(screen, x, y, w, h, value, max_value, color):
    """Centered bar: grows right for +, left for -."""
    pygame.draw.rect(screen, (55, 58, 80), (x, y, w, h), border_radius=3)
    pygame.draw.line(screen, DIM, (x + w // 2, y), (x + w // 2, y + h))
    frac = max(-1.0, min(1.0, value / max_value))
    bw = int(abs(frac) * w / 2)
    bx = x + w // 2 if frac >= 0 else x + w // 2 - bw
    pygame.draw.rect(screen, color, (bx, y + 2, bw, h - 4), border_radius=2)


def draw_arm(screen, font, sim: Sim):
    lo_a, hi_a = PROPS.angle_range
    lo_l, hi_l = PROPS.length_range

    # reachable workspace (annulus sector)
    outer = [to_screen(lo_a + (hi_a - lo_a) * i / 40, hi_l) for i in range(41)]
    inner = [to_screen(lo_a + (hi_a - lo_a) * i / 40, lo_l) for i in range(41)]
    pygame.draw.polygon(screen, (32, 36, 58), outer + inner[::-1])
    pygame.draw.lines(screen, (60, 66, 100), False, outer, 1)
    pygame.draw.lines(screen, (60, 66, 100), False, inner, 1)
    for ang in (lo_a, hi_a):
        pygame.draw.line(screen, (90, 70, 70), PIVOT, to_screen(ang, hi_l + 0.05), 1)

    # ground line
    pygame.draw.line(screen, (70, 74, 100), (40, PIVOT[1] + 40), (800, PIVOT[1] + 40), 2)
    pygame.draw.polygon(screen, (70, 74, 100),
                        [PIVOT, (PIVOT[0] - 25, PIVOT[1] + 40), (PIVOT[0] + 25, PIVOT[1] + 40)])

    # trail of the end effector
    if len(sim.trail) > 1:
        pygame.draw.lines(screen, (220, 200, 90), False, list(sim.trail), 1)

    # setpoint ghost
    if sim.setpoint:
        st, sl = motors_to_joints(*sim.setpoint)
        tip = to_screen(st, sl)
        pygame.draw.line(screen, (140, 110, 200), PIVOT, tip, 2)
        pygame.draw.circle(screen, (200, 160, 255), (int(tip[0]), int(tip[1])), 9, 2)
        label = font.render(sim.setpoint_state.name, True, (200, 160, 255))
        screen.blit(label, (tip[0] + 12, tip[1] - 10))

    # telescoping stages: base + num_stages segments, each min-length long
    theta, length = sim.joints()
    n = PROPS.num_stages
    seg = lo_l
    ux, uy = math.cos(theta), -math.sin(theta)
    nx, ny = -uy, ux
    for k in range(n + 1):
        start = k * (length - seg) / n if n else 0
        end = start + seg
        hw = 13 - k * 4
        shade = 190 - k * 35
        p0 = (PIVOT[0] + ux * start * PX_PER_M, PIVOT[1] + uy * start * PX_PER_M)
        p1 = (PIVOT[0] + ux * end * PX_PER_M, PIVOT[1] + uy * end * PX_PER_M)
        poly = [(p0[0] + nx * hw, p0[1] + ny * hw), (p1[0] + nx * hw, p1[1] + ny * hw),
                (p1[0] - nx * hw, p1[1] - ny * hw), (p0[0] - nx * hw, p0[1] - ny * hw)]
        pygame.draw.polygon(screen, (shade, shade, shade + 20), poly)
        pygame.draw.polygon(screen, (40, 40, 50), poly, 1)

    tip = to_screen(theta, length)
    pygame.draw.circle(screen, (255, 220, 90), (int(tip[0]), int(tip[1])), 7)
    pygame.draw.circle(screen, (60, 60, 70), PIVOT, 16)
    pygame.draw.circle(screen, (200, 200, 210), PIVOT, 16, 2)

    # joint velocity arrows at the tip
    theta_d = K_PIV * (sim.a.vel + sim.b.vel)
    length_d = K_EXT * (sim.a.vel - sim.b.vel)
    pv = (-math.sin(theta) * theta_d * length, math.cos(theta) * theta_d * length)  # tangential m/s
    ev = (math.cos(theta) * length_d, math.sin(theta) * length_d)                  # radial m/s
    for (vx, vy), col in ((pv, (255, 120, 220)), (ev, (90, 230, 230))):
        end = (tip[0] + vx * 120, tip[1] - vy * 120)
        if math.hypot(vx, vy) > 0.01:
            pygame.draw.line(screen, col, tip, end, 3)

    hud = [
        f"angle  {math.degrees(theta):7.1f} deg   ({math.degrees(theta_d):+7.1f} deg/s)",
        f"length {length:7.3f} m     ({length_d:+7.3f} m/s)",
        f"gravity {'ON' if sim.gravity else 'OFF'}",
    ]
    for i, line in enumerate(hud):
        screen.blit(font.render(line, True, TEXT), (20, 16 + i * 20))
    screen.blit(font.render("pink = pivot motion   cyan = extension motion   yellow = tip path",
                            True, DIM), (20, 690))
    if sim.at_stop:
        screen.blit(font.render(f"AT HARD STOP: {sim.at_stop}", True, BAD), (20, 76))


def draw_motor_card(screen, font, big, m: Motor, x, y, target):
    w, h = 440, 165
    pygame.draw.rect(screen, PANEL, (x, y, w, h), border_radius=8)
    pygame.draw.rect(screen, m.color, (x, y, 6, h), border_top_left_radius=8, border_bottom_left_radius=8)
    screen.blit(big.render(f"Motor {m.name}", True, m.color), (x + 18, y + 8))

    badge = font.render(f" {m.mode} ", True, BG)
    pygame.draw.rect(screen, MODE_COLOR[m.mode], (x + 150, y + 12, badge.get_width(), 20), border_radius=4)
    screen.blit(badge, (x + 150, y + 13))
    screen.blit(font.render(m.status, True, STATUS_COLOR.get(m.status, TEXT)),
                (x + 160 + badge.get_width(), y + 13))

    # dial (spoke turns at shaft/20 so you can actually see it)
    cx, cy, r = x + 385, y + 60, 38
    pygame.draw.circle(screen, (55, 58, 80), (cx, cy), r)
    pygame.draw.circle(screen, m.color, (cx, cy), r, 2)
    ang = m.pos / 20
    pygame.draw.line(screen, TEXT, (cx, cy), (cx + math.cos(ang) * r * 0.9, cy - math.sin(ang) * r * 0.9), 3)
    screen.blit(font.render("dial = shaft/20", True, DIM), (cx - 55, cy + r + 6))

    rows = [
        f"position {m.pos / TAU:8.2f} rot" + (f"   target {target / TAU:7.2f}" if target is not None else ""),
        f"speed    {m.vel * 60 / TAU:8.0f} rpm",
        f"torque   {m.torque:8.2f} Nm   ~{abs(m.torque) / KT:5.0f} A",
    ]
    for i, line in enumerate(rows):
        screen.blit(font.render(line, True, TEXT), (x + 18, y + 44 + i * 20))
    screen.blit(font.render("vel", True, DIM), (x + 18, y + 113))
    draw_bar(screen, x + 60, y + 112, 250, 16, m.vel, FREE_SPEED, m.color)
    screen.blit(font.render("trq", True, DIM), (x + 18, y + 137))
    draw_bar(screen, x + 60, y + 136, 250, 16, m.torque, STALL_TORQUE, WARN)


def describe_motion(sim: Sim) -> tuple[str, tuple]:
    va, vb = sim.a.vel, sim.b.vel
    t = 3.0
    if abs(va) < t and abs(vb) < t:
        return "Arm still: neither motor turning", DIM
    if abs(vb) < t:
        return "Only A turning: B is a wall, so A splits into pivot AND extend", WARN
    if abs(va) < t:
        return "Only B turning: A is a wall, so B splits into pivot AND retract", WARN
    s, d = abs(va + vb), abs(va - vb)
    if d < 0.1 * s:
        return "A = B  ->  pure pivot", GOOD
    if s < 0.1 * d:
        return "A = -B  ->  pure extension", GOOD
    return "Mixed: pivot + extension at once", TEXT


def draw_diff_panel(screen, font, sim: Sim, x, y):
    w, h = 440, 150
    pygame.draw.rect(screen, PANEL, (x, y, w, h), border_radius=8)
    va, vb = sim.a.vel, sim.b.vel
    piv, spool = (va + vb) / 2, (va - vb) / 2
    screen.blit(font.render("Differential", True, TEXT), (x + 14, y + 8))
    screen.blit(font.render("pivot in (A+B)/2", True, (255, 120, 220)), (x + 14, y + 34))
    draw_bar(screen, x + 190, y + 33, 230, 16, piv, MANUAL_SPEED * 2, (255, 120, 220))
    screen.blit(font.render("spool in (A-B)/2", True, (90, 230, 230)), (x + 14, y + 58))
    draw_bar(screen, x + 190, y + 57, 230, 16, spool, MANUAL_SPEED * 2, (90, 230, 230))

    msg, col = describe_motion(sim)
    screen.blit(font.render(msg, True, col), (x + 14, y + 88))
    notes = []
    for m in (sim.a, sim.b):
        if m.status == "BACKDRIVEN":
            notes.append(f"{m.name} is being BACKDRIVEN by the load")
    if notes:
        screen.blit(font.render(" | ".join(notes), True, BAD), (x + 14, y + 112))


HELP = [
    "Q/A  drive A +/-      W/S  drive B +/-",
    "Up/Dn pivot (A=B)     Rt/Lt extend (A=-B)",
    "1 SCORING  2 STOWED  3 INTAKE  4 sequence",
    "Z / X  cycle A / B:  HOLD > COAST > DEAD",
    "G gravity   T clear trail   R reset",
]


def main():
    pygame.init()
    screen = pygame.display.set_mode((1280, 720))
    pygame.display.set_caption("Differential arm")
    clock = pygame.time.Clock()
    font = pygame.font.SysFont("consolas", 15)
    big = pygame.font.SysFont("consolas", 22, bold=True)
    sim = Sim()

    running = True
    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_1:
                    sim.go_to(ArmState.SCORING)
                elif event.key == pygame.K_2:
                    sim.go_to(ArmState.STOWED)
                elif event.key == pygame.K_3:
                    sim.go_to(ArmState.INTAKE)
                elif event.key == pygame.K_4:
                    sim.run_sequence([ArmState.STOWED, ArmState.INTAKE, ArmState.STOWED, ArmState.SCORING])
                elif event.key == pygame.K_z:
                    sim.a.mode = MODES[(MODES.index(sim.a.mode) + 1) % 3]
                elif event.key == pygame.K_x:
                    sim.b.mode = MODES[(MODES.index(sim.b.mode) + 1) % 3]
                elif event.key == pygame.K_g:
                    sim.gravity = not sim.gravity
                elif event.key == pygame.K_t:
                    sim.trail.clear()
                elif event.key == pygame.K_r:
                    sim.reset()

        keys = pygame.key.get_pressed()
        manual_a = manual_b = None
        if keys[pygame.K_q]:
            manual_a = MANUAL_SPEED
        if keys[pygame.K_a]:
            manual_a = -MANUAL_SPEED
        if keys[pygame.K_w]:
            manual_b = MANUAL_SPEED
        if keys[pygame.K_s]:
            manual_b = -MANUAL_SPEED
        # joint-space keys command BOTH motors through the differential
        piv = (MANUAL_SPEED if keys[pygame.K_UP] else 0) - (MANUAL_SPEED if keys[pygame.K_DOWN] else 0)
        ext = (MANUAL_SPEED if keys[pygame.K_RIGHT] else 0) - (MANUAL_SPEED if keys[pygame.K_LEFT] else 0)
        if piv or ext:
            manual_a, manual_b = piv + ext, piv - ext
        if manual_a is not None or manual_b is not None:
            sim.cancel_setpoint()

        for _ in range(SUBSTEPS):
            sim.step(manual_a, manual_b)
        theta, length = sim.joints()
        sim.trail.append(to_screen(theta, length))

        screen.fill(BG)
        draw_arm(screen, font, sim)
        sp = sim.setpoint
        draw_motor_card(screen, font, big, sim.a, 820, 15, sp[0] if sp else None)
        draw_motor_card(screen, font, big, sim.b, 820, 190, sp[1] if sp else None)
        draw_diff_panel(screen, font, sim, 820, 365)
        pygame.draw.rect(screen, PANEL, (820, 525, 440, 180), border_radius=8)
        for i, line in enumerate(HELP):
            screen.blit(font.render(line, True, TEXT if i < 4 else DIM), (834, 540 + i * 24))
        if sim.setpoint_state:
            seq = f"  (+{len(sim.sequence)} queued)" if sim.sequence else ""
            screen.blit(font.render(f"setpoint: {sim.setpoint_state.name}{seq}", True, (200, 160, 255)),
                        (834, 540 + len(HELP) * 24 + 8))

        pygame.display.flip()
        clock.tick(FPS)

    pygame.quit()


if __name__ == "__main__":
    main()
