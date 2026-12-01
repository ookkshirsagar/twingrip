#!/usr/bin/env python3
"""Record the simulation as MP4 videos and GIFs for the repository.

    python3 scripts/media/record_videos.py            # everything
    python3 scripts/media/record_videos.py lift       # one clip

Needs ffmpeg and an OpenGL context (EGL works headless: MUJOCO_GL=egl). The
motions are the ones the stage tests run; only lights and sky are added.
Output goes to docs/media/.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from twingrip.cell import Cell  # noqa: E402
from twingrip.control import RigidGraspController  # noqa: E402
from twingrip.description import ARMS  # noqa: E402
from twingrip.grasp import GraspSpec, read_waypoints, solve_waypoints  # noqa: E402
from twingrip.sim import ContactMonitor, move_duration, pad_contacts, play, quintic  # noqa: E402

OUT = REPO / "docs" / "media"
WIDTH, HEIGHT, FPS = 1280, 720, 30
GIF_WIDTH, GIF_FPS = 640, 12


def decorate(spec):
    spec.add_texture(name="sky", type=mujoco.mjtTexture.mjTEXTURE_SKYBOX,
                     builtin=mujoco.mjtBuiltin.mjBUILTIN_GRADIENT,
                     rgb1=[0.62, 0.70, 0.80], rgb2=[0.16, 0.19, 0.24], width=512, height=512)
    spec.worldbody.add_light(pos=[-1.5, -2.2, 2.6], dir=[0.5, 0.6, -0.62], diffuse=[0.25, 0.25, 0.25],
                             type=mujoco.mjtLightType.mjLIGHT_DIRECTIONAL, castshadow=False)
    spec.add_texture(name="tiles", type=mujoco.mjtTexture.mjTEXTURE_2D, builtin=mujoco.mjtBuiltin.mjBUILTIN_CHECKER,
                     rgb1=[0.36, 0.39, 0.43], rgb2=[0.32, 0.35, 0.39], width=512, height=512)
    floor = spec.add_material(name="floor_tiles", texrepeat=[3.0, 3.0], texuniform=True, reflectance=0.0)
    textures = [""] * mujoco.mjtTextureRole.mjNTEXROLE
    textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "tiles"
    floor.textures = textures
    geom = spec.geom("floor")
    geom.material, geom.rgba = "floor_tiles", [1.0, 1.0, 1.0, 1.0]


def media_cell():
    cell = Cell(decorate=decorate)
    visual = cell.model.vis
    visual.global_.offwidth, visual.global_.offheight = WIDTH, HEIGHT
    visual.quality.offsamples, visual.quality.shadowsize = 8, 4096
    visual.headlight.ambient[:] = 0.3
    visual.headlight.diffuse[:] = 0.25
    return cell


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    try:
        return ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/{name}", size)
    except OSError:
        return ImageFont.load_default(size)


class Recorder:
    """Renders the cell at a fixed frame rate and writes one clip."""

    def __init__(self, cell, name, title, view=(118.0, -24.0, 2.6, (0.0, -0.45, 0.93))):
        self.cell, self.name, self.title = cell, name, title
        self.camera = mujoco.MjvCamera()
        azimuth, elevation, distance, lookat = view
        self.camera.azimuth, self.camera.elevation, self.camera.distance = azimuth, elevation, distance
        self.camera.lookat = np.array(lookat)
        self.option = mujoco.MjvOption()
        self.renderer = mujoco.Renderer(cell.model, height=HEIGHT, width=WIDTH)
        self.fonts = font(34, bold=True), font(28), font(24)
        self.start, self.frames = None, 0
        OUT.mkdir(parents=True, exist_ok=True)
        self.path = OUT / f"{name}.mp4"
        self.partial = OUT / f"{name}.partial.mp4"  # renamed only when the run is accepted
        self.encoder = subprocess.Popen(
            ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
             "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow",
             "-crf", "22", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(self.partial)],
            stdin=subprocess.PIPE)

    def capture(self, phase, details=()):
        """Call after every physics step; writes a frame when one is due."""
        time = self.cell.data.time
        if self.start is None:
            self.start = time
        if time - self.start < self.frames / FPS:
            return
        self.renderer.update_scene(self.cell.data, camera=self.camera, scene_option=self.option)
        image = Image.fromarray(self.renderer.render()).convert("RGBA")
        self._write(self._label(image, phase, details))

    def hold(self, seconds, phase, details=()):
        """Freeze the current view for a while (title or result card)."""
        self.renderer.update_scene(self.cell.data, camera=self.camera, scene_option=self.option)
        image = self._label(Image.fromarray(self.renderer.render()).convert("RGBA"), phase, details)
        for _ in range(int(seconds * FPS)):
            self._write(image)

    def restart_clock(self):
        """Use after jumping the simulation to a saved state."""
        self.start = self.cell.data.time - self.frames / FPS

    def _label(self, image, phase, details):
        title, large, small = self.fonts
        layer = Image.new("RGBA", image.size, (0, 0, 0, 0))
        draw = ImageDraw.Draw(layer)
        draw.rectangle([0, 0, WIDTH, 62], fill=(12, 16, 24, 190))
        draw.text((24, 12), self.title, font=title, fill=(255, 255, 255, 255))
        draw.text((WIDTH - 24, 20), "MuJoCo simulation", font=small, fill=(190, 200, 215, 255), anchor="ra")
        top = HEIGHT - 92
        draw.rectangle([0, top, WIDTH, HEIGHT], fill=(12, 16, 24, 190))
        draw.text((24, top + 10), phase, font=large, fill=(255, 190, 90, 255))
        draw.text((24, top + 52), "      ".join(details), font=small, fill=(230, 235, 242, 255))
        return Image.alpha_composite(image, layer).convert("RGB")

    def _write(self, image):
        self.encoder.stdin.write(image.tobytes())
        self.frames += 1

    def discard(self):
        """Throw the recording away, leaving any earlier clip untouched."""
        self.encoder.stdin.close()
        self.encoder.wait()
        self.partial.unlink(missing_ok=True)
        self.renderer.close()

    def close(self, gif_speed=1.0):
        self.encoder.stdin.close()
        if self.encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg failed for {self.path}")
        self.partial.replace(self.path)
        self.renderer.close()
        gif = self.path.with_suffix(".gif")
        chain = (f"setpts=PTS/{gif_speed},fps={GIF_FPS},scale={GIF_WIDTH}:-1:flags=lanczos,split[a][b];"
                 "[a]palettegen=max_colors=160:stats_mode=diff[p];"
                 "[b][p]paletteuse=dither=bayer:bayer_scale=4:diff_mode=rectangle")
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(self.path), "-vf", chain,
                        "-loop", "0", str(gif)], check=True)
        for path in (self.path, gif):
            print(f"wrote {path.relative_to(REPO)}  {path.stat().st_size / 1e6:.1f} MB")
        print(f"      {self.frames / FPS:.1f} s of video")


def grip_line(cell):
    contacts = pad_contacts(cell)
    return "grip force: left {:4.1f} N, right {:4.1f} N".format(
        *(contacts[a]["normal_force"] for a in ARMS))


def check_clean(monitor, clip):
    if not monitor.clean:
        clip.discard()
        raise RuntimeError(f"{clip.name}: unwanted contact, not publishing this clip: {monitor.report()}")


def lift():
    """Stage 3: approach, grip, lift, set down, home."""
    cell = media_cell()
    waypoints = read_waypoints()
    monitor = ContactMonitor(cell)
    clip = Recorder(cell, "cooperative_lift", "Two UR10e arms lift one object")
    rest = cell.cube_pose()[0][2]
    phases = (
        ("Approach", "home", "pre_grasp", 2.5), ("Close both pads", "pre_grasp", "contact", 1.5),
        ("Grip", "contact", "contact", 0.8), ("Lift together", "contact", "lifted", 2.0),
        ("Hold", "lifted", "lifted", 2.0), ("Set down", "lifted", "contact", 2.0),
        ("Release", "contact", "pre_grasp", 1.5), ("Return home", "pre_grasp", "home", 2.5),
    )
    for label, start, end, minimum in phases:
        for _ in play(cell, waypoints[start], waypoints[end], move_duration(waypoints[start], waypoints[end], minimum)):
            monitor.update()
            height = (cell.cube_pose()[0][2] - rest) * 1000
            clip.capture(label, (grip_line(cell), f"object height: {max(height, 0.0):4.1f} mm"))
    check_clean(monitor, clip)
    clip.close(gif_speed=1.5)


def moves():
    """Stage 4: the coordinated-motion controller moving the held object."""
    cell = media_cell()
    waypoints = read_waypoints()
    waypoints["ready"] = solve_waypoints(cell, GraspSpec(lift=0.05))["lifted"]
    for start, end, seconds in (("home", "pre_grasp", 2.5), ("pre_grasp", "contact", 1.5),
                                ("contact", "contact", 1.0), ("contact", "ready", 1.5), ("ready", "ready", 0.5)):
        for _ in play(cell, waypoints[start], waypoints[end], move_duration(waypoints[start], waypoints[end], seconds)):
            pass
    controller = RigidGraspController(cell)
    controller.capture()
    start_position, start_rotation = cell.cube_pose()
    monitor = ContactMonitor(cell)
    clip = Recorder(cell, "coordinated_moves", "Moving a held object with both arms")

    # (label, translation from the ready pose [m], turn about vertical [deg])
    route = (("Lift", (0.0, 0.0, 0.08), 0.0), ("Slide toward the bases", (0.0, 0.12, 0.04), 0.0),
             ("Turn 25 degrees", (0.0, 0.06, 0.04), 25.0), ("Turn the other way, to -20 degrees", (0.0, 0.06, 0.04), -20.0),
             ("Return", (0.0, 0.0, 0.0), 0.0))
    previous = (np.zeros(3), 0.0)
    for label, translation, yaw in route:
        goal = (np.array(translation), yaw)
        move_steps = int(2.2 / cell.model.opt.timestep)
        total = move_steps + int(0.5 / cell.model.opt.timestep)
        for step in range(total):
            s = quintic((step + 1) / move_steps)
            position = start_position + previous[0] + s * (goal[0] - previous[0])
            turn = previous[1] + s * (goal[1] - previous[1])
            rotation = Rotation.from_euler("z", turn, degrees=True) * start_rotation
            controller.step(position, rotation)
            monitor.update()
            error = np.linalg.norm(position - cell.cube_pose()[0]) * 1000
            clip.capture(label, (grip_line(cell), f"object lags target by {error:4.1f} mm"))
        previous = goal
    check_clean(monitor, clip)
    clip.close(gif_speed=1.5)


CLIPS = {"lift": lift, "moves": moves}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("clips", nargs="*", help=f"any of: {', '.join(CLIPS)} (default: all)")
    names = parser.parse_args().clips or list(CLIPS)
    unknown = [n for n in names if n not in CLIPS]
    if unknown:
        parser.error(f"unknown clip {unknown}; choose from {list(CLIPS)}")
    for name in names:
        CLIPS[name]()


if __name__ == "__main__":
    main()
