import math
import sys
from dataclasses import dataclass

import pygame


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


@dataclass
class Vec2:
    x: float
    y: float

    def __add__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x + other.x, self.y + other.y)

    def __sub__(self, other: "Vec2") -> "Vec2":
        return Vec2(self.x - other.x, self.y - other.y)

    def __mul__(self, k: float) -> "Vec2":
        return Vec2(self.x * k, self.y * k)

    def dot(self, other: "Vec2") -> float:
        return self.x * other.x + self.y * other.y

    def length(self) -> float:
        return math.hypot(self.x, self.y)

    def normalized(self) -> "Vec2":
        l = self.length()
        if l <= 1e-9:
            return Vec2(0.0, 0.0)
        return Vec2(self.x / l, self.y / l)


@dataclass
class Drone:
    pos: Vec2
    vel: Vec2
    yaw: float  # radians
    yaw_rate: float
    z: float  # altitude
    vz: float

    crashed: bool = False
    landed: bool = False


@dataclass
class World:
    size: Vec2
    obstacles: list[pygame.Rect]
    target_pad: pygame.Rect


class Game:
    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Drone Fly")

        self.screen = pygame.display.set_mode((1280, 720))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.big_font = pygame.font.SysFont("consolas", 34, bold=True)

        self.show_debug = False
        self.paused = False

        self.world = self._make_world()
        self.drone = Drone(
            pos=Vec2(self.world.size.x * 0.2, self.world.size.y * 0.5),
            vel=Vec2(0.0, 0.0),
            yaw=0.0,
            yaw_rate=0.0,
            z=8.0,
            vz=0.0,
        )

        self.camera = Vec2(self.drone.pos.x, self.drone.pos.y)
        self.camera_zoom = 1.0

        self._landing_score: float | None = None

    def _make_world(self) -> World:
        size = Vec2(3000.0, 2000.0)

        obstacles: list[pygame.Rect] = []
        obstacles.append(pygame.Rect(900, 450, 160, 650))
        obstacles.append(pygame.Rect(1250, 200, 110, 420))
        obstacles.append(pygame.Rect(1600, 1100, 260, 150))
        obstacles.append(pygame.Rect(2000, 650, 350, 120))
        obstacles.append(pygame.Rect(2150, 1050, 170, 500))

        target_pad = pygame.Rect(int(size.x * 0.78), int(size.y * 0.52), 160, 110)
        return World(size=size, obstacles=obstacles, target_pad=target_pad)

    def run(self) -> None:
        while True:
            dt = self.clock.tick(120) / 1000.0
            dt = min(dt, 1 / 30)  # avoid huge steps after alt-tab

            self._handle_events()
            if not self.paused:
                self._update(dt)
            self._render(dt)

    def _handle_events(self) -> None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    self.paused = not self.paused
                elif event.key == pygame.K_TAB:
                    self.show_debug = not self.show_debug
                elif event.key == pygame.K_RETURN and (self.drone.crashed or self.drone.landed):
                    self.__init__()
                    return

    def _update(self, dt: float) -> None:
        keys = pygame.key.get_pressed()

        if self.drone.crashed or self.drone.landed:
            return

        # Inputs (arcade-but-plausible)
        boost = 1.65 if (keys[pygame.K_LSHIFT] or keys[pygame.K_RSHIFT]) else 1.0
        yaw_in = (1.0 if keys[pygame.K_e] else 0.0) - (1.0 if keys[pygame.K_q] else 0.0)
        pitch_in = (1.0 if keys[pygame.K_w] else 0.0) - (1.0 if keys[pygame.K_s] else 0.0)
        roll_in = (1.0 if keys[pygame.K_d] else 0.0) - (1.0 if keys[pygame.K_a] else 0.0)
        throttle_in = (1.0 if keys[pygame.K_r] else 0.0) - (1.0 if keys[pygame.K_f] else 0.0)
        brake = keys[pygame.K_SPACE]

        # Yaw dynamics (smoothed)
        yaw_rate_target = yaw_in * 2.8  # rad/s
        self.drone.yaw_rate = lerp(self.drone.yaw_rate, yaw_rate_target, 1 - math.exp(-dt * 12.0))
        self.drone.yaw += self.drone.yaw_rate * dt
        self.drone.yaw = (self.drone.yaw + math.pi) % (2 * math.pi) - math.pi

        # Body-frame desired acceleration, rotated to world frame
        acc_body = Vec2(roll_in, pitch_in)
        acc_mag = 950.0 * boost
        acc_body = acc_body * acc_mag

        c = math.cos(self.drone.yaw)
        s = math.sin(self.drone.yaw)
        acc_world = Vec2(acc_body.x * c - acc_body.y * s, acc_body.x * s + acc_body.y * c)

        # Altitude: simple throttle -> vertical accel with damping
        vertical_acc = throttle_in * 26.0 - self.drone.vz * 1.8
        self.drone.vz += vertical_acc * dt
        self.drone.z += self.drone.vz * dt

        # Soft floor at z=0 with landing/crash logic
        if self.drone.z <= 0.0:
            self.drone.z = 0.0
            if abs(self.drone.vz) > 6.2 or self.drone.vel.length() > 210.0:
                self.drone.crashed = True
                self.drone.vz = 0.0
                self.drone.vel = self.drone.vel * 0.25
            else:
                # "landed" only if on target pad and near-still
                on_pad = self.world.target_pad.collidepoint(int(self.drone.pos.x), int(self.drone.pos.y))
                if on_pad and self.drone.vel.length() < 80.0:
                    self.drone.landed = True
                    self._landing_score = self._compute_landing_score()
                self.drone.vz = 0.0

        # Horizontal dynamics: acceleration, drag, brake
        drag = 0.78 if self.drone.z > 0.3 else 0.55
        self.drone.vel = self.drone.vel + acc_world * dt
        self.drone.vel = self.drone.vel * math.exp(-drag * dt)
        if brake:
            self.drone.vel = self.drone.vel * math.exp(-6.0 * dt)

        speed_limit = 950.0
        spd = self.drone.vel.length()
        if spd > speed_limit:
            self.drone.vel = self.drone.vel * (speed_limit / spd)

        new_pos = self.drone.pos + self.drone.vel * dt
        new_pos.x = clamp(new_pos.x, 0.0, self.world.size.x)
        new_pos.y = clamp(new_pos.y, 0.0, self.world.size.y)

        # Obstacle collision only matters at low altitude
        drone_radius = 18
        if self.drone.z < 3.0:
            drone_rect = pygame.Rect(int(new_pos.x - drone_radius), int(new_pos.y - drone_radius), drone_radius * 2, drone_radius * 2)
            if any(drone_rect.colliderect(o) for o in self.world.obstacles):
                self.drone.crashed = True
                self.drone.vel = self.drone.vel * 0.15
                self.drone.vz = 0.0
            else:
                self.drone.pos = new_pos
        else:
            self.drone.pos = new_pos

        # Camera follows drone (with smoothing)
        cam_target = self.drone.pos
        self.camera.x = lerp(self.camera.x, cam_target.x, 1 - math.exp(-dt * 6.5))
        self.camera.y = lerp(self.camera.y, cam_target.y, 1 - math.exp(-dt * 6.5))
        self.camera_zoom = lerp(self.camera_zoom, 1.0 + clamp(self.drone.z / 45.0, 0.0, 0.75), 1 - math.exp(-dt * 3.5))

    def _compute_landing_score(self) -> float:
        center = Vec2(self.world.target_pad.centerx, self.world.target_pad.centery)
        dist = (self.drone.pos - center).length()
        dist_score = clamp(1.0 - dist / 160.0, 0.0, 1.0)
        v_score = clamp(1.0 - self.drone.vel.length() / 100.0, 0.0, 1.0)
        return 100.0 * (0.65 * dist_score + 0.35 * v_score)

    def _world_to_screen(self, p: Vec2) -> pygame.Vector2:
        w, h = self.screen.get_size()
        scale = self.camera_zoom
        sx = (p.x - self.camera.x) * scale + w / 2
        sy = (p.y - self.camera.y) * scale + h / 2
        return pygame.Vector2(sx, sy)

    def _render(self, dt: float) -> None:
        self.screen.fill((10, 12, 18))

        self._draw_world()
        self._draw_drone()
        self._draw_hud(dt)

        if self.paused:
            self._draw_center_text("PAUSA", "Esc per riprendere")
        if self.drone.crashed:
            self._draw_center_text("CRASH", "Invio per ricominciare")
        if self.drone.landed:
            score_txt = f"Atterraggio! Punteggio: {self._landing_score:.0f}" if self._landing_score is not None else "Atterraggio!"
            self._draw_center_text(score_txt, "Invio per ricominciare")

        pygame.display.flip()

    def _draw_world(self) -> None:
        # Grid
        w, h = self.screen.get_size()
        scale = self.camera_zoom
        grid_step = 120
        grid_color = (22, 26, 36)

        left = self.camera.x - (w / 2) / scale
        right = self.camera.x + (w / 2) / scale
        top = self.camera.y - (h / 2) / scale
        bottom = self.camera.y + (h / 2) / scale

        gx0 = int(math.floor(left / grid_step) * grid_step)
        gy0 = int(math.floor(top / grid_step) * grid_step)

        for x in range(gx0, int(right) + grid_step, grid_step):
            p1 = self._world_to_screen(Vec2(float(x), top))
            p2 = self._world_to_screen(Vec2(float(x), bottom))
            pygame.draw.line(self.screen, grid_color, p1, p2, 1)
        for y in range(gy0, int(bottom) + grid_step, grid_step):
            p1 = self._world_to_screen(Vec2(left, float(y)))
            p2 = self._world_to_screen(Vec2(right, float(y)))
            pygame.draw.line(self.screen, grid_color, p1, p2, 1)

        # World bounds rectangle
        bounds = pygame.Rect(0, 0, int(self.world.size.x), int(self.world.size.y))
        tl = self._world_to_screen(Vec2(bounds.left, bounds.top))
        br = self._world_to_screen(Vec2(bounds.right, bounds.bottom))
        pygame.draw.rect(self.screen, (40, 50, 70), pygame.Rect(tl.x, tl.y, br.x - tl.x, br.y - tl.y), 2)

        # Obstacles
        for o in self.world.obstacles:
            tl = self._world_to_screen(Vec2(o.left, o.top))
            br = self._world_to_screen(Vec2(o.right, o.bottom))
            r = pygame.Rect(tl.x, tl.y, br.x - tl.x, br.y - tl.y)
            pygame.draw.rect(self.screen, (120, 60, 70), r)
            pygame.draw.rect(self.screen, (160, 90, 100), r, 2)

        # Target pad
        pad = self.world.target_pad
        tl = self._world_to_screen(Vec2(pad.left, pad.top))
        br = self._world_to_screen(Vec2(pad.right, pad.bottom))
        r = pygame.Rect(tl.x, tl.y, br.x - tl.x, br.y - tl.y)
        pygame.draw.rect(self.screen, (40, 120, 80), r)
        pygame.draw.rect(self.screen, (90, 220, 140), r, 2)

    def _draw_drone(self) -> None:
        p = self._world_to_screen(self.drone.pos)
        scale = self.camera_zoom

        # Shadow intensity by altitude
        shadow_alpha = int(clamp(220 - self.drone.z * 10, 35, 200))
        shadow_r = int((20 + self.drone.z * 0.55) * scale)
        shadow = pygame.Surface((shadow_r * 2 + 2, shadow_r * 2 + 2), pygame.SRCALPHA)
        pygame.draw.circle(shadow, (0, 0, 0, shadow_alpha), (shadow_r + 1, shadow_r + 1), shadow_r)
        self.screen.blit(shadow, (p.x - shadow_r - 1, p.y - shadow_r - 1))

        # Drone body as oriented triangle
        size = 18 * scale
        yaw = self.drone.yaw
        fwd = pygame.Vector2(math.cos(yaw), math.sin(yaw))
        right = pygame.Vector2(-fwd.y, fwd.x)

        nose = p + fwd * (size * 1.2)
        left = p - fwd * (size * 0.7) - right * (size * 0.9)
        rgt = p - fwd * (size * 0.7) + right * (size * 0.9)

        body_color = (220, 235, 255) if not self.drone.crashed else (255, 120, 120)
        pygame.draw.polygon(self.screen, body_color, [nose, rgt, left])
        pygame.draw.polygon(self.screen, (40, 60, 90), [nose, rgt, left], 2)

        # Altitude ring
        ring_r = int((26 + self.drone.z * 0.35) * scale)
        pygame.draw.circle(self.screen, (70, 90, 130), (int(p.x), int(p.y)), ring_r, 1)

    def _draw_hud(self, dt: float) -> None:
        speed = self.drone.vel.length()
        hud_lines = [
            f"SPD  {speed:6.1f}",
            f"ALT  {self.drone.z:6.2f}",
            f"YAW  {math.degrees(self.drone.yaw):7.1f}°",
        ]

        # Target guidance
        to_pad = Vec2(self.world.target_pad.centerx, self.world.target_pad.centery) - self.drone.pos
        dist = to_pad.length()
        hud_lines.append(f"DIST {dist:6.1f}")

        x, y = 14, 14
        for line in hud_lines:
            surf = self.font.render(line, True, (220, 230, 245))
            self.screen.blit(surf, (x, y))
            y += 22

        # Simple instruction footer
        footer = "WASD muovi  Q/E ruota  R/F quota  Shift boost  Spazio freno  Esc pausa  Tab debug"
        surf = self.font.render(footer, True, (170, 185, 210))
        self.screen.blit(surf, (14, self.screen.get_height() - 28))

        if self.show_debug:
            dbg = [
                f"dt={dt*1000:.1f}ms",
                f"pos=({self.drone.pos.x:.1f},{self.drone.pos.y:.1f})",
                f"vel=({self.drone.vel.x:.1f},{self.drone.vel.y:.1f})",
                f"vz={self.drone.vz:.2f}",
            ]
            y = 14
            for line in dbg:
                surf = self.font.render(line, True, (255, 210, 120))
                self.screen.blit(surf, (self.screen.get_width() - 320, y))
                y += 22

    def _draw_center_text(self, title: str, subtitle: str) -> None:
        w, h = self.screen.get_size()
        overlay = pygame.Surface((w, h), pygame.SRCALPHA)
        overlay.fill((0, 0, 0, 140))
        self.screen.blit(overlay, (0, 0))

        t = self.big_font.render(title, True, (240, 245, 255))
        s = self.font.render(subtitle, True, (210, 220, 235))

        self.screen.blit(t, (w / 2 - t.get_width() / 2, h / 2 - 42))
        self.screen.blit(s, (w / 2 - s.get_width() / 2, h / 2 + 8))


def main() -> None:
    try:
        Game().run()
    except KeyboardInterrupt:
        pygame.quit()
        raise


if __name__ == "__main__":
    if sys.platform == "win32":
        # High-DPI friendliness on Windows (best-effort)
        try:
            import ctypes

            ctypes.windll.user32.SetProcessDPIAware()  # type: ignore[attr-defined]
        except Exception:
            pass
    main()

