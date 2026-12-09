"""Vanishing pen scenario: start in presentation, hold, then perform the trick.

The first five seconds are intentionally static so the operator can place the
pen/tape. After that, the existing v18 cover, secret, sweep, and flourish
phases are replayed without the relaxed-to-presentation opening. The viewer
stays at the final flourish pose instead of returning to relaxed.
"""

import argparse
import json
import math
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

from vanishing_pen_ik_v18 import PHYSICS_SCENE, PhysicsIKPreview, VanishingPenIKSolver


HOLD_PRESENTATION_SECONDS = 5.0
TRICK_AFTER_HOLD_SECONDS = 35.0
TOTAL_DURATION = HOLD_PRESENTATION_SECONDS + TRICK_AFTER_HOLD_SECONDS


class PresentationStartSolver(VanishingPenIKSolver):
    """Reuse the tested IK choreography with a presentation starting pose."""

    def __init__(self, model, data, gesture_seconds=TRICK_AFTER_HOLD_SECONDS):
        super().__init__(model, data)
        if not math.isfinite(gesture_seconds) or gesture_seconds <= 0:
            raise ValueError("gesture_seconds harus positif dan finite")
        self.gesture_seconds = gesture_seconds
        self.total_duration = HOLD_PRESENTATION_SECONDS + gesture_seconds
        # Move the right palm forward before crossing toward the left hand.
        # The cover endpoint stays fixed so the pen remains reachable.
        self.approach_forward_arc_m = 0.05
        # Start opening when SWEEP begins, after the secret thumb fold. The
        # whole sweep is available for the fingers at the same speed limit.
        self.sweep_open_delay = 0.0

    def build_poses(self):
        super().build_poses()
        # At 1.15 rad, the index base intersects the thumb tip as the thumb
        # folds. A slightly less closed index keeps that passage clear.
        index = self.j["l_Index_Proximal--palmL:1"]
        thumb_axis = self.j["l_Thumb_axis--palmL:1"]
        for pose in self.q_poses[:4]:
            pose[index] = 0.95
            # The original 0.60-rad start loaded this servo at its provisional
            # force limit during the fold. 0.75 rad clears the index and lets
            # the same 0.3 Nm servo track without saturation in the long run.
            pose[thumb_axis] = 0.75

    def secret_geometry(self):
        """Bring the right palm near the hidden pen in the SECRET phase."""
        cover, away = super().secret_geometry()
        saved = self.data.qpos.copy()
        self.data.qpos[:] = self.q_poses[2]
        for name in (
            "l_Thumb_axis--palmL:1", "l_Thumb_Methacarpal--Thumb_axis",
            "l_Thumb_Proximal--Thumb_Methacarpal",
            "l_Thumb_Distal--Thumb_Proximal",
            "l_palm_axis:1--forearm:1", "l_palmL:1--palm_axis:1",
        ):
            self.data.qpos[self.j[name]] = 0.0
        mujoco.mj_forward(self.model, self.data)
        pen = self.data.geom_xpos[self.pen_geom_id].copy()
        self.data.qpos[:] = saved
        mujoco.mj_forward(self.model, self.data)
        direction = cover - pen
        distance = np.linalg.norm(direction)
        if distance < 1e-6:
            raise ValueError("Target cover dan pulpen bertumpuk")
        return pen + direction * (0.12 / distance), away

    def setup_presentation(self):
        self.data.qpos[:] = self.q_poses[0]
        mujoco.mj_forward(self.model, self.data)

    def setup_home(self):
        self.setup_presentation()

    def step_scenario(self, elapsed):
        if elapsed < HOLD_PRESENTATION_SECONDS:
            self.data.qpos[:] = self.q_poses[0]
            mujoco.mj_forward(self.model, self.data)
            return "HOLD: PRESENTATION (PLACE PEN/TAPE)"

        if elapsed >= self.total_duration:
            # Keep the last IK solution reached. Resetting to the authored key
            # pose here introduced a joint jump at exactly 17 seconds.
            mujoco.mj_forward(self.model, self.data)
            return "HOLD: FINAL FLOURISH POSE"

        # Skip the old relaxed -> presentation and short presentation hold.
        # Start exactly at the beginning of the cover phase (old t_norm=.23),
        # then stretch the remaining .69 of the original choreography over
        # the configured trick duration.
        progress = min(
            1.0,
            (elapsed - HOLD_PRESENTATION_SECONDS) / self.gesture_seconds,
        )
        # Stop just before v18's return phase starts at .92.
        old_t_norm = 0.23 + 0.689999 * progress
        return self.step_ik(old_t_norm)


class PresentationPhysicsPreview(PhysicsIKPreview):
    """Actuator-driven MuJoCo preview for this presentation-start scenario."""

    def __init__(self, duration=TOTAL_DURATION, max_command_speed=0.3):
        if not math.isfinite(duration) or duration <= HOLD_PRESENTATION_SECONDS:
            raise ValueError("duration harus lebih panjang dari presentation hold")
        super().__init__(duration=duration, max_command_speed=max_command_speed)
        # The parent builds a long v18 phase schedule. This scenario supplies
        # its own scenario clock and must not run that inherited schedule.
        self.duration = duration
        self.time_scale = 1.0
        self.solver = PresentationStartSolver(
            self.model, self.reference, duration - HOLD_PRESENTATION_SECONDS)
        self.solver.setup_presentation()
        start = self.reference.qpos[self.qaddr].copy()
        self.command = np.clip(start, self.lower, self.upper)
        self.target = self.command.copy()
        self.reference.qpos[self.qaddr] = self.command
        self.data.qpos[self.qaddr] = self.command
        self.data.ctrl[:] = self.command[self.actuator_joints]
        mujoco.mj_forward(self.model, self.data)
        self.previous_reference = self.command.copy()

    def normalized_reference_time(self, physical_time):
        if physical_time < HOLD_PRESENTATION_SECONDS:
            return 0.20
        if physical_time >= self.reference_duration:
            return 0.919999
        progress = ((physical_time - HOLD_PRESENTATION_SECONDS) /
                    (self.reference_duration - HOLD_PRESENTATION_SECONDS))
        return 0.23 + 0.689999 * np.clip(progress, 0.0, 1.0)


def run_physics_preview(headless=False, export=None, settle=2.0, max_speed=0.3,
                        gesture_seconds=TRICK_AFTER_HOLD_SECONDS):
    if not math.isfinite(gesture_seconds) or gesture_seconds <= 0:
        raise ValueError("gesture_seconds harus positif dan finite")
    sim = PresentationPhysicsPreview(HOLD_PRESENTATION_SECONDS + gesture_seconds,
                                     max_speed)
    sim.prepare_start(settle)
    print("PHYSICS: {} actuators, mj_step 500 Hz, IK/reference 125 Hz".format(sim.model.nu))
    print("Presentation hold: {:.1f} s; gesture: {:.1f} s".format(
        HOLD_PRESENTATION_SECONDS, gesture_seconds))

    viewer = None
    completed = False
    error = None
    try:
        if not headless:
            viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
            viewer.cam.lookat = [0.12, 0.0, 0.62]
            viewer.cam.distance = 1.45
            viewer.cam.azimuth = 180.0
            viewer.cam.elevation = -2.0
        wall_start = time.monotonic()
        final_step = int(math.ceil((sim.duration + settle) / sim.dt))
        while sim.steps < final_step:
            if viewer is not None and not viewer.is_running():
                break
            sim.step()
            if viewer is not None and sim.steps % 16 == 0:
                viewer.sync()
                time.sleep(max(0.0, min(0.032, wall_start + sim.data.time - time.monotonic())))
        completed = sim.steps == final_step
    except KeyboardInterrupt:
        print("Preview dihentikan pengguna")
    except RuntimeError as exc:
        error = str(exc)
    finally:
        if viewer is not None:
            viewer.close()

    report = sim.report(completed)
    report["error"] = error
    report["scenario"] = "presentation_hold_then_sweep_flourish_no_return"
    if export is not None:
        with Path(export).open("w", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print("Laporan fisika tersimpan:", export)
    print("Selesai={} | tracking error maksimum: {:.2f} deg | penetrasi baru: {:.2f} mm".format(
        completed, math.degrees(float(np.max(sim.max_error))), sim.max_penetration * 1000.0))
    print("Validasi simulasi:", "LULUS" if report["simulation_checks_passed"] else "BELUM LULUS")
    print("Jarak minimum telapak kanan-pulpen saat SECRET: {:.1f} cm".format(
        report["min_secret_right_palm_to_pen_distance_m"] * 100.0))
    if not report["simulation_checks_passed"]:
        for failure in report["validation_failures"]:
            print("GAGAL:", failure)
    if error:
        raise RuntimeError(error)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Presentation-start physics preview")
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--export", type=Path)
    parser.add_argument("--settle", type=float, default=2.0)
    parser.add_argument("--max-speed", type=float, default=0.3)
    parser.add_argument("--gesture-seconds", type=float,
                        default=TRICK_AFTER_HOLD_SECONDS,
                        help="Durasi gerak setelah 5 s hold; default 35 s")
    parser.add_argument("--require-pass", action="store_true",
                        help="Exit code 2 bila salah satu syarat simulasi gagal")
    args = parser.parse_args()
    report = run_physics_preview(args.headless, args.export, args.settle,
                                 args.max_speed, args.gesture_seconds)
    if args.require_pass and not report["simulation_checks_passed"]:
        raise SystemExit(2)
