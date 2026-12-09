"""
================================================================================
🧙‍♂️ ROBOTIS THORMANG3 - FULL IK "THE VANISHING PEN" (RELAXED START)
    DENGAN OUTPUT LIVE STREAMING KOORDINAT 3D KONTINU (PULPEN & JARI TANGAN)
================================================================================
Cara Menjalankan:
  • python3 vanishing_pen_ik_fix.py   # Preview fisika melalui aktuator + mj_step
  • python3 vanishing_pen_ik_fix.py --kinematic  # Viewer IK lama
Parameter aktuator preview belum dikalibrasi ke robot nyata.
================================================================================
"""

import csv
import json
import math
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np
import time

def quintic_s_curve(t):
    """Polinomial Quintic Minimum-Jerk C^2-Continuous (10t^3 - 15t^4 + 6t^5)."""
    t = np.clip(t, 0.0, 1.0)
    return 10.0 * (t ** 3) - 15.0 * (t ** 4) + 6.0 * (t ** 5)

class VanishingPenIKSolver:
    def __init__(self, model, data):
        self.model = model
        self.data = data
        self.dt = model.opt.timestep
        self.damping = 0.04
        
        self.j = {}
        for i in range(model.njnt):
            name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i)
            if name:
                self.j[name] = model.jnt_qposadr[i]
                
        self.l_arm_joints = [
            "l_arm_sh_p1", "l_arm_sh_r", "l_arm_sh_p2", "l_arm_el_y",
            "l_forearm:1--base:1", "l_palm_axis:1--forearm:1", "l_palmL:1--palm_axis:1"
        ]
        self.r_arm_joints = [
            "r_arm_sh_p1", "r_arm_sh_r", "r_arm_sh_p2", "r_arm_el_y",
            "r_forearm:1--base:1", "r_palm_axis:1--forearm:1", "r_palm--palm_axis:1"
        ]
        
        self.l_qpos_adrs = [self.j[name] for name in self.l_arm_joints]
        self.r_qpos_adrs = [self.j[name] for name in self.r_arm_joints]
        
        self.r_palm_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "r_palm")
        self.l_palm_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_palmL:1")
        self.l_thumb_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "l_Thumb_Distal")
        self.pen_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "l_pen_body")
        
        self.all_left_finger_joints = [
            "l_Index_Proximal--palmL:1", "l_Index_Middle--Index_Proximal", "l_Index_Distal--Index_Middle",
            "l_Middle_Proximal--palmL:1", "l_Middle_Middle--Middle_Proximal", "l_Middle_Distal--Middle_Middle",
            "l_Ring_Proximal--palmL:1", "l_Ring_Middle--Ring_Proximal", "l_Ring_Distal--Ring_Middle",
            "l_Small_Proximal--palmL:1", "l_Small_Middle--Small_Proximal", "l_Small_Distal--Small_Middle",
            "l_Thumb_axis--palmL:1", "l_Thumb_Methacarpal--Thumb_axis",
            "l_Thumb_Proximal--Thumb_Methacarpal", "l_Thumb_Distal--Thumb_Proximal"
        ]
        self.all_right_finger_joints = [
            "r_Index_Proximal--palm", "r_Index_Middle--Index_Proximal", "r_Index_Distal--Index_Middle",
            "r_Middle_Proximal--palm", "r_Middle_Middle--Middle_Proximal", "r_Middle_Distal--Middle_Middle",
            "r_Ring_Proximal--palm", "r_Ring_Middle--Ring_Proximal", "r_Ring_Distal--Ring_Middle",
            "r_Small_Proximal--palm", "r_Small_Middle--Small_Proximal", "r_Small_Distal--Small_Middle",
            "r_Thumb_axis--palm", "r_Thumb_Methacarpal--Thumb_axis",
            "r_Thumb_Proximal--Thumb_Methacarpal", "r_Thumb_Distal--Thumb_Proximal"
        ]
        
        self.build_poses()
        
    def build_poses(self):
        j = self.j

        # Pose visual relaxed: kedua lengan turun dengan siku sedikit menekuk,
        # sedangkan jari dan ibu jari terbuka. Ini bukan qpos nol; qpos nol pada
        # model adalah referensi mekanik joint dan tidak terlihat seperti tangan
        # lemas manusia.
        # Pose relaxed hasil capture validate_mujoco.py. Ini sengaja dipakai
        # sebagai home IK juga, sehingga viewer validator dan animasi identik.
        q_relaxed = np.array([
            -0.018850, -0.031416,  0.204204,
             0.015708,  1.570800, -0.015708, -1.256640,  1.570800,
            -0.785398,  0.141372,  0.000000,  0.000000,  0.000000,
            -0.043164, -0.273918,  0.000002,  0.000000,  0.000006,
             0.000004,  0.000001,  0.000000,  0.000000,  0.000000,
             0.000004,  0.000003,  0.000001,
             0.031416, -1.570800, -0.015708,  1.256640, -1.366596,
            -0.052591,  0.261063,  0.000802,  0.000302,  0.000049,
             0.000868,  0.000180, -0.000025,  0.000669,  0.000261,
             0.000006, -0.033538, -0.275177,  0.000202,  0.000074,
             0.000606,  0.000237,  0.000039,
        ], dtype=float)
        self.q_relaxed = q_relaxed
        # Keep the authored home within the model's own joint ranges.
        for joint_id in range(self.model.njnt):
            if self.model.jnt_limited[joint_id]:
                adr = self.model.jnt_qposadr[joint_id]
                self.q_relaxed[adr] = np.clip(self.q_relaxed[adr], *self.model.jnt_range[joint_id])

        # Low starting pose authored by the user at 10:58 on 2026-11-03
        # (saved_pose.json / mjmodel.mjb). Only the eight shoulder/elbow values
        # are needed for hand placement; keep the v17 wrist/finger pose and all
        # presentation/cover/reveal key poses unchanged.
        saved_low_arms = {
            "l_arm_sh_p1": -0.109956, "l_arm_sh_r": 1.303764,
            "l_arm_sh_p2": 0.109956, "l_arm_el_y": -1.256328953764582,
            "r_arm_sh_p1": 0.03142135013944426, "r_arm_sh_r": -1.350888,
            "r_arm_sh_p2": 0.031416, "r_arm_el_y": 1.2565834948526717,
        }
        for name, angle in saved_low_arms.items():
            self.q_relaxed[j[name]] = angle

        self.q_poses = []
        
        # Pose 1: Pose Awal Mengepal Rapi (Jempol Lega Bebas Tabrakan)
        q1 = np.zeros(self.model.nq)
        q1[j["l_arm_sh_p1"]]          = 0.44
        q1[j["l_arm_sh_r"]]           = 0.22
        q1[j["l_arm_sh_p2"]]          = 0.12
        q1[j["l_arm_el_y"]]           = 0.95
        q1[j["l_forearm:1--base:1"]]  = 0.42
        q1[j["l_palm_axis:1--forearm:1"]] = -0.12
        q1[j["l_palmL:1--palm_axis:1"]]   = -0.05
        
        for f in ["l_Index_Proximal--palmL:1", "l_Middle_Proximal--palmL:1", "l_Ring_Proximal--palmL:1", "l_Small_Proximal--palmL:1"]:
            q1[j[f]] = 1.15
        for f in ["l_Index_Middle--Index_Proximal", "l_Middle_Middle--Middle_Proximal", "l_Ring_Middle--Ring_Proximal", "l_Small_Middle--Small_Proximal"]:
            q1[j[f]] = 1.00
        for f in ["l_Index_Distal--Index_Middle", "l_Middle_Distal--Middle_Middle", "l_Ring_Distal--Ring_Middle", "l_Small_Distal--Small_Middle"]:
            q1[j[f]] = 0.00
            
        # Keep the thumb clear of the palm mesh during presentation.
        q1[j["l_Thumb_axis--palmL:1"]]               = 0.60
        q1[j["l_Thumb_Methacarpal--Thumb_axis"]]     = 0.45
        q1[j["l_Thumb_Proximal--Thumb_Methacarpal"]] = 1.20
        q1[j["l_Thumb_Distal--Thumb_Proximal"]]     = 1.00
        
        # Tangan Kanan Bersiap di Atas
        q1[j["r_arm_sh_p1"]]          = 0.78
        q1[j["r_arm_sh_r"]]           = -0.78
        q1[j["r_arm_sh_p2"]]          = -0.65
        q1[j["r_arm_el_y"]]           = -0.50
        q1[j["r_forearm:1--base:1"]]  = -0.42
        q1[j["r_palm_axis:1--forearm:1"]] = -0.38
        q1[j["r_palm--palm_axis:1"]]  = 0.45
        
        # Pose 2: Approach (Meluncur Turun Mendekati Pulpen)
        q2 = q1.copy()
        q2[j["r_arm_sh_p1"]]          = 0.84
        q2[j["r_arm_sh_r"]]           = -1.30
        q2[j["r_arm_sh_p2"]]          = -0.90
        q2[j["r_arm_el_y"]]           = 0.10
        q2[j["r_forearm:1--base:1"]]  = -0.52
        q2[j["r_palm_axis:1--forearm:1"]] = -0.75
        q2[j["r_palm--palm_axis:1"]]  = 0.00
        
        # Pose 3: Full Cover Shield (Telapak Miring Menutup Total Jempol + Pulpen)
        q3 = q1.copy()
        q3[j["r_arm_sh_p1"]]          = 0.88
        q3[j["r_arm_sh_r"]]           = -1.50
        q3[j["r_arm_sh_p2"]]          = -1.05
        q3[j["r_arm_el_y"]]           = 0.40
        q3[j["r_forearm:1--base:1"]]  = -0.58
        q3[j["r_palm_axis:1--forearm:1"]] = -0.75
        q3[j["r_palm--palm_axis:1"]]  = -0.20
        
        # Pose 4: Sweep Downward & Open Wide
        q4 = q1.copy()
        q4[j["r_arm_sh_p1"]]          = 0.65
        q4[j["r_arm_sh_r"]]           = -0.65
        q4[j["r_arm_sh_p2"]]          = -0.35
        q4[j["r_arm_el_y"]]           = -0.80
        q4[j["r_forearm:1--base:1"]]  = -0.42
        q4[j["r_palm_axis:1--forearm:1"]] = -0.20
        q4[j["r_palm--palm_axis:1"]]  = 0.20
        
        # Pose 5: Grand Reveal (Kedua Tangan Membuka Lebar Rata Lurus 0.0)
        q5 = np.zeros(self.model.nq)
        q5[j["l_arm_sh_p1"]]          = 0.45
        q5[j["l_arm_sh_r"]]           = 0.25
        q5[j["l_arm_sh_p2"]]          = 0.15
        q5[j["l_arm_el_y"]]           = 0.95
        q5[j["l_forearm:1--base:1"]]  = 0.45
        q5[j["l_palm_axis:1--forearm:1"]] = 0.00
        q5[j["l_palmL:1--palm_axis:1"]]   = 0.00
        
        q5[j["r_arm_sh_p1"]]          = 0.63
        q5[j["r_arm_sh_r"]]           = -0.85
        q5[j["r_arm_sh_p2"]]          = -0.85
        q5[j["r_arm_el_y"]]           = -0.59
        q5[j["r_forearm:1--base:1"]]  = -0.39
        q5[j["r_palm_axis:1--forearm:1"]] = 0.00
        q5[j["r_palm--palm_axis:1"]]  = 0.00
        
        self.q_poses = [q1, q2, q3, q4, q5]
        for qp in self.q_poses:
            for name in ("torso_y", "head_y", "head_p"):
                qp[j[name]] = self.q_relaxed[j[name]]
        
        # Simpan target telapak kanan pada pose rileks untuk transisi pulang.
        self.data.qpos[:] = self.q_relaxed
        mujoco.mj_forward(self.model, self.data)
        self.relaxed_r_cartesian_target = self.data.xpos[self.r_palm_body_id].copy()

        self.r_cartesian_targets = []
        for qp in self.q_poses:
            self.data.qpos[:] = qp
            mujoco.mj_forward(self.model, self.data)
            self.r_cartesian_targets.append(self.data.xpos[self.r_palm_body_id].copy())
        self.r_cartesian_targets[2], self.sweep_away_dir = self.secret_geometry()
            
    def setup_home(self):
        self.return_start = None
        self.data.qpos[:] = self.q_relaxed
        mujoco.mj_forward(self.model, self.data)

    def posture_weight(self, t_norm):
        """0.5 di awal STEP 0, turun mulus ke 0.15 sebelum STEP 0 selesai."""
        s = quintic_s_curve((t_norm - 0.12) / 0.06)   # transisi di t_norm 0.12 -> 0.18
        return 0.5 + (0.15 - 0.5) * s

    def secret_geometry(self):
        """Target cover & arah 'menjauh', diukur di pose SECRET (bukan q5)."""
        q = self.q_poses[2].copy()
        for f in ("l_Thumb_axis--palmL:1", "l_Thumb_Methacarpal--Thumb_axis",
                  "l_Thumb_Proximal--Thumb_Methacarpal", "l_Thumb_Distal--Thumb_Proximal",
                  "l_palm_axis:1--forearm:1", "l_palmL:1--palm_axis:1"):
            q[self.j[f]] = 0.0   # di akhir SECRET jempol & pergelangan kiri = 0
        saved = self.data.qpos.copy()
        self.data.qpos[:] = q
        mujoco.mj_forward(self.model, self.data)
        cover = self.data.xpos[self.r_palm_body_id].copy()
        l_palm = self.data.xpos[self.l_palm_body_id].copy()
        self.data.qpos[:] = saved
        mujoco.mj_forward(self.model, self.data)
        away = cover - l_palm
        return cover, away / np.linalg.norm(away)
        
    def solve_ik_step(self, target_pos, q_rest, posture_weight=0.15):
        jacp = np.zeros((3, self.model.nv))
        mujoco.mj_jacBody(self.model, self.data, jacp, None, self.r_palm_body_id)
        
        J = jacp[:, self.r_qpos_adrs]
        current_pos = self.data.xpos[self.r_palm_body_id]
        error = target_pos - current_pos
        
        lambda_sq = (self.damping ** 2) * np.eye(3)
        J_dls = J.T @ np.linalg.inv(J @ J.T + lambda_sq)
        
        q_current = self.data.qpos[self.r_qpos_adrs]
        q_null = (q_rest - q_current) * posture_weight
        N = np.eye(len(self.r_qpos_adrs)) - J_dls @ J
        
        dq = J_dls @ error + N @ q_null
        # Small fixed IK update prevents a one-cycle correction jump at phase
        # transitions; the retimed reference supplies enough iterations.
        self.data.qpos[self.r_qpos_adrs] += dq * 0.08
        for adr in self.r_qpos_adrs:
            joint_id = int(np.searchsorted(self.model.jnt_qposadr, adr))
            if self.model.jnt_limited[joint_id]:
                self.data.qpos[adr] = np.clip(self.data.qpos[adr], *self.model.jnt_range[joint_id])

    def step_ik(self, t_norm):
        j = self.j
        previous = self.data.qpos.copy()
        if t_norm < 0.92:
            self.return_start = None
        
        # Timing dipadatkan di opening, lalu flourish diberi ruang lebih panjang.
        # 1. FASE 0: Relaxed -> Presentation (t in [0.00, 0.18]).
        # Target IK ikut bergerak dari relaxed, jadi frame pertama tidak
        # langsung memberi koreksi besar ke actuator tangan kanan.
        if t_norm < 0.18:
            alpha = quintic_s_curve(t_norm / 0.18)
            q_target = (1.0 - alpha) * self.q_relaxed + alpha * self.q_poses[0]
            self.data.qpos[:] = q_target
            target_r = (1.0 - alpha) * self.relaxed_r_cartesian_target + alpha * self.r_cartesian_targets[0]
            q_r_rest = (1.0 - alpha) * self.q_relaxed[self.r_qpos_adrs] + alpha * self.q_poses[0][self.r_qpos_adrs]
            status = "STEP 0: RELAXED -> PRESENTATION"

        # 2. HOLD PRESENTATION (t in [0.18, 0.23]). Robot berhenti sebentar
        # setelah pose presentasi tercapai sebelum mulai menutup pulpen.
        elif t_norm < 0.23:
            self.data.qpos[:] = self.q_poses[0]
            target_r = self.r_cartesian_targets[0]
            q_r_rest = self.q_poses[0][self.r_qpos_adrs]
            status = "HOLD: PRESENTATION"
            
        # 3. FASE 1: Presentation -> Cover (t in [0.23, 0.37])
        elif t_norm < 0.37:
            alpha = (t_norm - 0.23) / 0.14
            s = quintic_s_curve(alpha)
            target_r = (1.0 - s) * self.r_cartesian_targets[0] + s * self.r_cartesian_targets[2]
            # Optional forward detour during cover; endpoints remain unchanged.
            forward_arc = getattr(self, "approach_forward_arc_m", 0.0)
            target_r = target_r + forward_arc * np.sin(np.pi * s) * np.array([1.0, 0.0, 0.0])
            q_r_rest = (1.0 - s) * self.q_poses[0][self.r_qpos_adrs] + s * self.q_poses[2][self.r_qpos_adrs]

            # Tahan thumb selama telapak kanan masih menutup pulpen. Flip baru
            # dimulai setelah cover selesai, saat masuk secret move.
            thumb_s = quintic_s_curve((t_norm - 0.37) / 0.15)
            self.data.qpos[j["l_Thumb_axis--palmL:1"]]               = self.q_poses[0][j["l_Thumb_axis--palmL:1"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_Thumb_Methacarpal--Thumb_axis"]]     = self.q_poses[0][j["l_Thumb_Methacarpal--Thumb_axis"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_Thumb_Proximal--Thumb_Methacarpal"]] = self.q_poses[0][j["l_Thumb_Proximal--Thumb_Methacarpal"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_Thumb_Distal--Thumb_Proximal"]]     = self.q_poses[0][j["l_Thumb_Distal--Thumb_Proximal"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_palm_axis:1--forearm:1"]]           = self.q_poses[0][j["l_palm_axis:1--forearm:1"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_palmL:1--palm_axis:1"]]             = self.q_poses[0][j["l_palmL:1--palm_axis:1"]] * (1.0 - thumb_s)
            status = "STEP 1: APPROACH (MENUTUP PULPEN)"
            
        # 4. FASE 2: Secret Move (t in [0.37, 0.52])
        elif t_norm < 0.52:
            alpha = (t_norm - 0.37) / 0.15
            s = quintic_s_curve(alpha)
            # Telapak kanan sudah menutup dulu; baru thumb melakukan flip.
            thumb_s = quintic_s_curve((t_norm - 0.37) / 0.15)
            
            target_r = self.r_cartesian_targets[2]
            q_r_rest = self.q_poses[2][self.r_qpos_adrs]
            
            self.data.qpos[j["l_Thumb_axis--palmL:1"]]               = self.q_poses[0][j["l_Thumb_axis--palmL:1"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_Thumb_Methacarpal--Thumb_axis"]]     = self.q_poses[0][j["l_Thumb_Methacarpal--Thumb_axis"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_Thumb_Proximal--Thumb_Methacarpal"]] = self.q_poses[0][j["l_Thumb_Proximal--Thumb_Methacarpal"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_Thumb_Distal--Thumb_Proximal"]]     = self.q_poses[0][j["l_Thumb_Distal--Thumb_Proximal"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_palm_axis:1--forearm:1"]]           = self.q_poses[0][j["l_palm_axis:1--forearm:1"]] * (1.0 - thumb_s)
            self.data.qpos[j["l_palmL:1--palm_axis:1"]]             = self.q_poses[0][j["l_palmL:1--palm_axis:1"]] * (1.0 - thumb_s)
            status = "STEP 2: SECRET MOVE (LIPAT JEMPOL)"

        # 5. HOLD SECRET (t in [0.52, 0.58]). Tahan sebentar agar pose secret
        # terbaca jelas sebelum sweep dimulai.
        elif t_norm < 0.58:
            self.data.qpos[:] = self.q_poses[2]
            for f in [
                "l_Thumb_axis--palmL:1",
                "l_Thumb_Methacarpal--Thumb_axis",
                "l_Thumb_Proximal--Thumb_Methacarpal",
                "l_Thumb_Distal--Thumb_Proximal",
            ]:
                self.data.qpos[j[f]] = 0.0
            self.data.qpos[j["l_palm_axis:1--forearm:1"]] = 0.0
            self.data.qpos[j["l_palmL:1--palm_axis:1"]] = 0.0
            target_r = self.r_cartesian_targets[2]
            q_r_rest = self.q_poses[2][self.r_qpos_adrs]
            status = "HOLD: SECRET (PULPEN TERTUTUP)"
            
        # 6. FASE 3: Sweep & DYNAMIC UNCLENCH (t in [0.58, 0.73])
        elif t_norm < 0.73:
            alpha = (t_norm - 0.58) / 0.15
            s = quintic_s_curve(alpha)
            
            target_r = (1.0 - s) * self.r_cartesian_targets[2] + s * self.r_cartesian_targets[4]
            # Lengkungkan jalur: di tengah SWEEP telapak kanan menjauh dari kepalan kiri,
            # supaya lengan bawah kanan tidak menyapu jari kiri.
            SWEEP_ARC = 0.06   # meter, tonjolan maksimum di tengah sweep
            target_r = target_r + SWEEP_ARC * np.sin(np.pi * s) * self.sweep_away_dir
            q_r_rest = (1.0 - s) * self.q_poses[2][self.r_qpos_adrs] + s * self.q_poses[4][self.r_qpos_adrs]
            
            for adr in self.l_qpos_adrs:
                # The secret move ends with these two wrist joints at zero.
                start = 0.0 if adr in (j["l_palm_axis:1--forearm:1"], j["l_palmL:1--palm_axis:1"]) else self.q_poses[0][adr]
                self.data.qpos[adr] = (1.0 - s) * start + s * self.q_poses[4][adr]
                
            # Tunda pembukaan jari kiri: tangan kanan menjauh dulu.
            OPEN_DELAY = getattr(self, "sweep_open_delay", 0.4)   # bagian SWEEP sebelum jari mulai membuka (0..1)
            open_s = quintic_s_curve((alpha - OPEN_DELAY) / (1.0 - OPEN_DELAY))
            clench = 1.0 - open_s
            for f in ["l_Index_Proximal--palmL:1", "l_Middle_Proximal--palmL:1", "l_Ring_Proximal--palmL:1", "l_Small_Proximal--palmL:1"]:
                self.data.qpos[j[f]] = self.q_poses[0][j[f]] * clench
            for f in ["l_Index_Middle--Index_Proximal", "l_Middle_Middle--Middle_Proximal", "l_Ring_Middle--Ring_Proximal", "l_Small_Middle--Small_Proximal"]:
                self.data.qpos[j[f]] = self.q_poses[0][j[f]] * clench
            for f in ["l_Index_Distal--Index_Middle", "l_Middle_Distal--Middle_Middle", "l_Ring_Distal--Ring_Middle", "l_Small_Distal--Small_Middle",
                      "l_Thumb_axis--palmL:1", "l_Thumb_Methacarpal--Thumb_axis", "l_Thumb_Proximal--Thumb_Methacarpal", "l_Thumb_Distal--Thumb_Proximal"]:
                self.data.qpos[j[f]] = 0.00
                
            for f in self.all_right_finger_joints:
                self.data.qpos[j[f]] = 0.00
                
            status = "STEP 3: SWEEP (BUKA TANGAN KIRI)"

        # 7. HOLD OPEN (t in [0.73, 0.80]). Pastikan sweep selesai sebelum
        # kedua tangan melakukan flourish.
        elif t_norm < 0.80:
            self.data.qpos[:] = self.q_poses[4]
            for f in self.all_left_finger_joints + self.all_right_finger_joints:
                self.data.qpos[j[f]] = 0.0
            # Sweep berakhir di q5; jangan reset tangan kanan ke q4 di sini,
            # karena itu membuat telapak meloncat saat memasuki flourish.
            target_r = self.r_cartesian_targets[4]
            q_r_rest = self.q_poses[4][self.r_qpos_adrs]
            status = "HOLD: OPEN (SIAP FLOURISH)"
            
        # 8. FASE 4: DUAL FLOURISH WAVE (t in [0.80, 0.92])
        elif t_norm < 0.92:
            flourish_alpha = quintic_s_curve((t_norm - 0.80) / 0.12)
            tau = (t_norm - 0.80) / 0.12 * 4.0 * np.pi
            wave_fade = np.sin(np.pi * (t_norm - 0.80) / 0.12) ** 2
            # Sweep dan hold sama-sama berakhir di q5. Flourish hanya memberi
            # wave kecil di sekitar target ini, tanpa perpindahan vertikal.
            base_target = self.r_cartesian_targets[4]
            target_r = base_target + np.array(
                [0.0, 0.03 * wave_fade * np.sin(tau), 0.03 * wave_fade * np.cos(tau)]
            )
            q_r_rest = self.q_poses[4][self.r_qpos_adrs].copy()
            q_r_rest[4:] += wave_fade * np.array([0.08 * np.cos(tau), 0.12 * np.sin(tau), 0.06 * np.sin(tau)])
            
            self.data.qpos[j["r_palm_axis:1--forearm:1"]] = self.q_poses[4][j["r_palm_axis:1--forearm:1"]] + 0.12 * wave_fade * np.sin(tau)
            self.data.qpos[j["l_palm_axis:1--forearm:1"]] = self.q_poses[4][j["l_palm_axis:1--forearm:1"]] + 0.12 * wave_fade * np.sin(tau)
            self.data.qpos[j["r_forearm:1--base:1"]]     = self.q_poses[4][j["r_forearm:1--base:1"]] + 0.08 * wave_fade * np.cos(tau)
            self.data.qpos[j["l_forearm:1--base:1"]]     = self.q_poses[4][j["l_forearm:1--base:1"]] + 0.08 * wave_fade * np.cos(tau)
            self.data.qpos[j["l_palmL:1--palm_axis:1"]]   = self.q_poses[4][j["l_palmL:1--palm_axis:1"]] + 0.06 * wave_fade * np.sin(tau)
            self.data.qpos[j["r_palm--palm_axis:1"]]      = self.q_poses[4][j["r_palm--palm_axis:1"]] + 0.06 * wave_fade * np.sin(tau)
            
            for f in self.all_left_finger_joints + self.all_right_finger_joints:
                self.data.qpos[j[f]] = 0.00
            status = "STEP 4: FLOURISH (TADAA! MELAMBAI)"
            
        # 9. FASE 5: Return Relaxed (t in [0.92, 1.00])
        else:
            alpha = (t_norm - 0.92) / 0.08
            s = quintic_s_curve(alpha)
            target_r = (1.0 - s) * self.r_cartesian_targets[4] + s * self.relaxed_r_cartesian_target
            q_r_rest = (1.0 - s) * self.q_poses[4][self.r_qpos_adrs] + s * self.q_relaxed[self.r_qpos_adrs]
            # Return memakai interpolasi joint langsung agar solver tidak
            # mengoreksi pose relaxed menjadi postur lain pada frame terakhir.
            self.data.qpos[self.r_qpos_adrs] = q_r_rest
            for adr in self.l_qpos_adrs:
                self.data.qpos[adr] = (1.0 - s) * self.q_poses[4][adr] + s * self.q_relaxed[adr]
            for f in self.all_left_finger_joints + self.all_right_finger_joints:
                self.data.qpos[j[f]] = 0.00
            status = "STEP 5: RETURN RELAXED"
            
        if status.startswith("STEP 5: RETURN"):
            if self.return_start is None:
                self.return_start = previous.copy()
            # Return from the IK solution actually reached, including fingers.
            self.data.qpos[:] = (1.0 - s) * self.return_start + s * self.q_relaxed
        else:
            # Warm start from the preceding IK solution, never overwrite it
            # with a manually authored key pose at a phase boundary.
            self.data.qpos[self.r_qpos_adrs] = previous[self.r_qpos_adrs]
            if status.startswith("HOLD:"):
                self.data.qpos[:] = previous
            # Kunci torso & kepala SEBELUM IK, supaya IK melihat postur yang sama tiap fase.
            for name in ("torso_y", "head_y", "head_p"):
                self.data.qpos[j[name]] = self.q_relaxed[j[name]]
            mujoco.mj_forward(self.model, self.data)
            self.solve_ik_step(target_r, q_r_rest,
                               posture_weight=self.posture_weight(t_norm))
        for name in ("torso_y", "head_y", "head_p"):
            self.data.qpos[j[name]] = self.q_relaxed[j[name]]
        mujoco.mj_forward(self.model, self.data)
        return status

def run_clean_viewer_with_coordinates(xml_path):
    """
    Menampilkan simulasi 3D bersih dengan LIVE STREAMING KOORDINAT 3D
    dari Pulpen, Ujung Jempol Kiri, dan Telapak Tangan Kanan di Terminal secara Kontinu.
    """
    print("\n" + "="*85)
    print(" 🪄 ROBOTIS THORMANG3 - THE VANISHING PEN (LIVE 3D SIMULATION & COORDINATE STREAM)")
    print("="*85)
    print(f"{'Waktu (s)':<10} | {'Fase':<24} | {'Pen 3D [X,Y,Z]':<20} | {'Thumb 3D [X,Y,Z]':<20} | {'Right Palm [X,Y,Z]'}")
    print("-"*85)
    
    m = mujoco.MjModel.from_xml_path(xml_path)
    d = mujoco.MjData(m)
    solver = VanishingPenIKSolver(m, d)
    solver.setup_home()
    
    pen_gid = solver.pen_geom_id
    thumb_bid = solver.l_thumb_body_id
    r_palm_bid = solver.r_palm_body_id
    
    traj_duration = 12.0  # Timing dipadatkan; semua fase tetap proporsional.
    t_start = time.time()
    last_print_time = 0.0
    
    with mujoco.viewer.launch_passive(m, d) as viewer:
        viewer.cam.lookat = [0.12, 0.0, 0.62]
        viewer.cam.distance = 1.45
        viewer.cam.azimuth = 180.0
        viewer.cam.elevation = -2.0
        
        while viewer.is_running():
            elapsed = time.time() - t_start
            t_norm = (elapsed % traj_duration) / traj_duration
            status = solver.step_ik(t_norm)
            
            # Print koordinat secara kontinu setiap 0.15 detik
            if elapsed - last_print_time >= 0.15:
                last_print_time = elapsed
                pen_pos = d.geom_xpos[pen_gid]
                thumb_pos = d.xpos[thumb_bid]
                r_palm_pos = d.xpos[r_palm_bid]
                
                print(f"t={elapsed % traj_duration:4.2f}s    | {status:<24} | [{pen_pos[0]:.3f}, {pen_pos[1]:.3f}, {pen_pos[2]:.3f}] | [{thumb_pos[0]:.3f}, {thumb_pos[1]:.3f}, {thumb_pos[2]:.3f}] | [{r_palm_pos[0]:.3f}, {r_palm_pos[1]:.3f}, {r_palm_pos[2]:.3f}]")
                
            viewer.sync()
            time.sleep(0.015)


PHYSICS_SCENE = Path(__file__).resolve().parents[1] / "Asset/upper_thormang_assets/thormang3_upperbody_physics.xml"


class PhysicsIKPreview:
    def __init__(self, duration=36.0, max_command_speed=0.3):
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("duration must be finite and positive")
        if not math.isfinite(max_command_speed) or max_command_speed <= 0:
            raise ValueError("max_command_speed must be finite and positive")
        self.reference_duration = duration
        v = max_command_speed
        margin = 1.25   # cadangan: gerakan IK bisa sedikit lebih besar dari perkiraan
        # Fase:          S0    HOLD  APPR  SECR  HOLD  SWEEP HOLD  FLOUR RETURN
        travel       = (2.21, 0.0,  0.95, 0.0,  0.0,  1.00, 0.0,  0.80, 2.21)  # rad, gerakan terbesar
        min_seconds  = (18.0, 0.6,  1.0,  1.0,  0.5,  6.0,  0.5,  3.5,  15.0)  # s; S0 & RETURN lambat (bukan bagian sulap)
        seconds = [max(m, margin * 1.875 * d / v) for d, m in zip(travel, min_seconds)]
        # APPROACH & SECRET berbagi gerakan jempol (t_norm 0.30-0.48). Keduanya
        # harus punya "detik per satuan t_norm" yang sama, kalau tidak
        # kecepatan jempol patah di t_norm = 0.37.
        rate = max(seconds[2] / 0.14, seconds[3] / 0.15,
                   margin * 1.875 * 1.20 / v / 0.18)
        seconds[2], seconds[3] = rate * 0.14, rate * 0.15
        self.phase_seconds = tuple(seconds)
        bounds = (0.0, 0.18, 0.23, 0.37, 0.52, 0.58, 0.73, 0.80, 0.92, 1.0)
        self.phase_segments = []
        elapsed = 0.0
        for start, end, sec in zip(bounds[:-1], bounds[1:], seconds):
            self.phase_segments.append((elapsed, elapsed + sec, start, end))
            elapsed += sec
        self.duration = elapsed
        self.time_scale = self.duration / duration
        self.stretched_phases = ()   # dipertahankan supaya report() tidak errorself.reference_duration = duration
        self.max_command_speed = max_command_speed
        self.model = mujoco.MjModel.from_xml_path(str(PHYSICS_SCENE))
        m = self.model
        if m.nq != m.nv or m.nq != m.njnt:
            raise ValueError("This preview requires scalar joints")
        if m.nu != m.njnt or len(set(m.actuator_trnid[:, 0])) != m.njnt:
            raise ValueError("Expected one simulation servo per model joint")
        m.opt.timestep = 0.002
        m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        m.opt.gravity[:] = (0.0, 0.0, -9.81)
        # Remove the inherited ideal gravity compensation; actuators carry load.
        m.body_gravcomp[:] = 0.0
        self.dt = float(m.opt.timestep)
        self.control_stride = 4  # IK/command 125 Hz, physics 500 Hz.
        self.max_acceleration_limit = 2.0  # provisional simulation criterion
        self.names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
                      for j in range(m.njnt)]
        self.qaddr = m.jnt_qposadr.copy()
        self.dofaddr = m.jnt_dofadr.copy()
        self.actuator_joints = m.actuator_trnid[:, 0].copy()
        self.lower = np.where(m.jnt_limited, m.jnt_range[:, 0], -np.inf)
        self.upper = np.where(m.jnt_limited, m.jnt_range[:, 1], np.inf)
        self.reference = mujoco.MjData(m)
        self.solver = VanishingPenIKSolver(m, self.reference)
        self.solver.setup_home()
        initial = self.reference.qpos[self.qaddr].copy()
        self.initial_clipped = [self.names[i] for i in range(m.njnt)
                                if initial[i] < self.lower[i] or initial[i] > self.upper[i]]
        self.command = np.clip(initial, self.lower, self.upper)
        self.target = self.command.copy()
        self.data = mujoco.MjData(m)
        self.data.qpos[self.qaddr] = self.command  # reset only
        self.data.ctrl[:] = self.command[self.actuator_joints]
        mujoco.mj_forward(m, self.data)
        self.initial_overlaps = {}
        for contact in self.data.contact:
            if contact.dist < 0:
                bodies = tuple(sorted(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                    int(m.geom_bodyid[g])) for g in (contact.geom1, contact.geom2)))
                self.initial_overlaps[bodies] = max(self.initial_overlaps.get(bodies, 0.0), float(-contact.dist))
        self.steps = 0
        self.status = "INITIAL HOLD"
        self.max_error = np.zeros(m.njnt)
        self.max_error_time = np.zeros(m.njnt)
        self.max_error_phase = [None] * m.njnt
        self.max_plan_error = np.zeros(m.njnt)
        self.max_command_lag = np.zeros(m.njnt)
        self.max_reference_step = np.zeros(m.njnt)
        self.previous_reference = initial.copy()
        self.limiter_steps = 0
        self.max_speed = np.zeros(m.njnt)
        self.max_acceleration = np.zeros(m.njnt)
        self.previous_velocity = np.zeros(m.njnt)
        self.max_acceleration_change = np.zeros(m.njnt)
        self.previous_acceleration = np.zeros(m.njnt)
        self.saturation = np.zeros(m.nu, dtype=int)
        self.joint_saturation = np.zeros(m.njnt, dtype=int)
        self.reference_violations = set(self.initial_clipped)
        self.max_penetration = 0.0
        self.max_overlap_growth = 0.0
        self.overlap_growth_by_pair = {}
        self.worst_contact = None
        self.worst_contact_time = None
        self.worst_contact_phase = None
        self.samples = []
        self.command_samples = []
        self.min_secret_palm_pen_distance = float("inf")
        self.startup_settle_s = 0.0

    def prepare_start(self, settle_s=2.0):
        """Let physical state settle without baking servo sag into the authored plan."""
        m, d = self.model, self.data
        count = int(math.ceil(settle_s / self.dt))
        for _ in range(count):
            d.ctrl[:] = self.command[self.actuator_joints]
            mujoco.mj_step(m, d)
            if not np.isfinite(d.qpos).all() or np.any(d.warning.number):
                raise RuntimeError("MuJoCo unstable during initial servo settling")
        self.startup_settle_s = float(d.time)
        settled = d.qpos[self.qaddr].copy()
        offset = np.zeros(m.njnt)   # authored plan remains independent of simulated servo sag
        solver = self.solver
        solver.q_relaxed[self.qaddr] += offset
        solver.q_relaxed[self.qaddr] = np.clip(solver.q_relaxed[self.qaddr], self.lower, self.upper)
        for pose in solver.q_poses:
            pose[self.qaddr] = np.clip(pose[self.qaddr] + offset, self.lower, self.upper)
        solver.data.qpos[:] = solver.q_relaxed
        mujoco.mj_forward(m, solver.data)
        solver.relaxed_r_cartesian_target = solver.data.xpos[solver.r_palm_body_id].copy()
        solver.r_cartesian_targets = []
        for pose in solver.q_poses:
            solver.data.qpos[:] = pose
            mujoco.mj_forward(m, solver.data)
            solver.r_cartesian_targets.append(solver.data.xpos[solver.r_palm_body_id].copy())
        solver.r_cartesian_targets[2], solver.sweep_away_dir = solver.secret_geometry()
        solver.setup_home()
        self.reference.qpos[:] = solver.data.qpos
        start = self.reference.qpos[self.qaddr].copy()   # planned start, not sagged physical state
        self.command = start.copy()
        self.target = start.copy()
        d.ctrl[:] = start[self.actuator_joints]
        self.previous_reference = start.copy()
        self.previous_velocity = d.qvel[self.dofaddr].copy()
        self.previous_acceleration[:] = 0.0
        self.max_error[:] = 0.0
        self.max_error_time[:] = 0.0
        self.max_error_phase = [None] * m.njnt
        self.max_plan_error[:] = 0.0
        self.max_command_lag[:] = 0.0
        self.max_reference_step[:] = 0.0
        self.max_speed[:] = 0.0
        self.max_acceleration[:] = 0.0
        self.max_acceleration_change[:] = 0.0
        self.saturation[:] = 0
        self.joint_saturation[:] = 0
        self.initial_overlaps = {}
        mujoco.mj_forward(m, d)
        for contact in d.contact:
            if contact.dist < 0:
                pair = tuple(sorted(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                    int(m.geom_bodyid[g])) for g in (contact.geom1, contact.geom2)))
                self.initial_overlaps[pair] = max(self.initial_overlaps.get(pair, 0.0), float(-contact.dist))
        self.max_penetration = 0.0
        self.max_overlap_growth = 0.0
        self.overlap_growth_by_pair = {}
        self.worst_contact = None
        self.worst_contact_time = None
        self.worst_contact_phase = None
        self.samples = []
        self.command_samples = []
        self.min_secret_palm_pen_distance = float("inf")

    def normalized_reference_time(self, physical_time):
        for start_t, end_t, start_n, end_n in self.phase_segments:
            if physical_time <= end_t:
                ratio = np.clip((physical_time - start_t) / (end_t - start_t), 0.0, 1.0)
                return start_n + ratio * (end_n - start_n)
        return 1.0

    def step(self):
        m, d = self.model, self.data
        if self.steps % self.control_stride == 0:
            # This is a kinematic REFERENCE, never the physical MjData state.
            self.status = self.solver.step_ik(self.normalized_reference_time(self.steps * self.dt))
            raw = self.reference.qpos[self.qaddr].copy()
            if not np.isfinite(raw).all():
                raise RuntimeError("IK reference contains nonfinite positions")
            invalid = (raw < self.lower - 1e-6) | (raw > self.upper + 1e-6)
            self.reference_violations.update(np.array(self.names)[invalid])
            self.max_reference_step = np.maximum(self.max_reference_step, np.abs(raw - self.previous_reference))
            self.previous_reference = raw.copy()
            self.target = np.clip(raw, self.lower, self.upper)
            step_limit = self.max_command_speed * self.dt * self.control_stride
            delta = self.target - self.command
            self.limiter_steps += int(np.any(np.abs(delta) > step_limit + 1e-12))
            self.command += np.clip(delta, -step_limit, step_limit)
            self.max_command_lag = np.maximum(self.max_command_lag, np.abs(raw - self.command))
            self.command_samples.append([round(self.steps * self.dt, 6)] + self.command.tolist())
        d.ctrl[:] = self.command[self.actuator_joints]
        previous_time = d.time
        mujoco.mj_step(m, d)
        if (not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()
                or d.time <= previous_time or np.any(d.warning.number)):
            raise RuntimeError("MuJoCo reported numerical instability; preview stopped")
        self.steps += 1
        tracking_error = np.abs(d.qpos[self.qaddr] - self.command)
        changed = tracking_error > self.max_error
        self.max_error_time[changed] = d.time
        for joint_id in np.flatnonzero(changed):
            self.max_error_phase[joint_id] = self.status
        self.max_error = np.maximum(self.max_error, tracking_error)
        self.max_plan_error = np.maximum(self.max_plan_error, np.abs(d.qpos[self.qaddr] - self.previous_reference))
        self.max_speed = np.maximum(self.max_speed, np.abs(d.qvel[self.dofaddr]))
        acceleration = (d.qvel[self.dofaddr] - self.previous_velocity) / self.dt
        self.max_acceleration = np.maximum(self.max_acceleration, np.abs(acceleration))
        self.max_acceleration_change = np.maximum(
            self.max_acceleration_change, np.abs(acceleration - self.previous_acceleration))
        self.previous_velocity = d.qvel[self.dofaddr].copy()
        self.previous_acceleration = acceleration
        lo, hi = m.actuator_forcerange.T
        limited = m.actuator_forcelimited.astype(bool) & (hi > lo)
        margin = (hi - lo) * 0.005
        self.saturation += limited & ((d.actuator_force <= lo + margin) | (d.actuator_force >= hi - margin))
        lo, hi = m.jnt_actfrcrange.T
        limited = m.jnt_actfrclimited.astype(bool) & (hi > lo)
        margin = (hi - lo) * 0.005
        force = d.qfrc_actuator[self.dofaddr]
        self.joint_saturation += limited & ((force <= lo + margin) | (force >= hi - margin))
        for contact in d.contact:
            if -contact.dist > self.max_penetration:
                pair = tuple(sorted(mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY,
                    int(m.geom_bodyid[g])) for g in (contact.geom1, contact.geom2)))
                if pair in self.initial_overlaps:
                    growth = max(0.0, -contact.dist - self.initial_overlaps[pair])
                    self.overlap_growth_by_pair[pair] = max(self.overlap_growth_by_pair.get(pair, 0.0), growth)
                    self.max_overlap_growth = max(self.max_overlap_growth, growth)
                else:
                    self.max_penetration = float(-contact.dist)
                    self.worst_contact = list(pair)
                    self.worst_contact_time = float(d.time)
                    self.worst_contact_phase = self.status
        if self.status.startswith("STEP 2:") or self.status.startswith("HOLD: SECRET"):
            pen = d.geom_xpos[self.solver.pen_geom_id]
            palm = d.xpos[self.solver.r_palm_body_id]
            self.min_secret_palm_pen_distance = min(
                self.min_secret_palm_pen_distance, float(np.linalg.norm(palm - pen)))
        if self.steps % 25 == 0:  # 20 Hz diagnostic trace
            self.samples.append({
                "t": round(float(d.time), 6), "phase": self.status,
                "command_rad": self.command.tolist(),
                "actual_rad": d.qpos[self.qaddr].tolist(),
                "velocity_rad_s": d.qvel[self.dofaddr].tolist(),
                "actuator_force": d.actuator_force.tolist(),
            })

    def report(self, completed):
        failures = []
        cmd = np.array([row[1:] for row in self.command_samples])
        ctrl_dt = self.dt * self.control_stride
        plan_acc = (np.abs(np.diff(cmd, 2, axis=0)).max(axis=0) / ctrl_dt ** 2
                    if len(cmd) > 2 else np.zeros(len(self.names)))
        if not completed:
            failures.append("Simulation did not complete")
        if self.reference_violations:
            failures.append("Original IK reference exceeds model joint limits")
        if np.max(self.max_error) > 0.04:
            failures.append("Simulated tracking error exceeds 0.04 rad")
        if self.limiter_steps or np.max(self.max_command_lag) > 0.001:
            failures.append("Reference needs rate limiting or command deviates from plan by > 0.001 rad")
        if np.any(self.saturation) or np.any(self.joint_saturation):
            failures.append("Actuator or joint force saturation detected")
        # Planned command acceleration at the 8 ms controller cadence. The
        # acceleration of light simulated fingers is noisy under contact.
        if np.max(plan_acc) > self.max_acceleration_limit:
            failures.append("Planned (command) acceleration exceeds provisional 2 rad/s^2 limit")
        if self.max_penetration > 0.001 or self.max_overlap_growth > 0.001:
            failures.append("Model contact penetration exceeds 1 mm")
        if self.min_secret_palm_pen_distance > 0.15:
            failures.append("Right palm does not approach within 0.15 m of pen during SECRET")
        # Pen coverage is an effect-quality check, not a motor-safety criterion.
        # Keep distance in the report for review; do not use it to certify a trick.
        return {
            "format": "mujoco-physics-ik-preview-v1",
            "ready_for_real_robot": False,
            "robot_commands_enabled": False,
            "completed": completed,
            "simulation_checks_passed": not failures,
            "validation_failures": failures,
            "physics_steps": self.steps,
            "simulated_seconds": float(self.data.time),
            "startup_settle_seconds": self.startup_settle_s,
            "timestep_s": self.dt,
            "ik_rate_hz": 1.0 / (self.dt * self.control_stride),
            "joint_names": self.names,
            "actuator_joint_names": [self.names[j] for j in self.actuator_joints],
            "actuator_count": self.model.nu,
            "gravity": self.model.opt.gravity.tolist(),
            "body_gravity_compensation": False,
            "uncalibrated_servo_parameters": True,
            "actuator_force_limits": self.model.actuator_forcerange.tolist(),
            "assumptions": [
                "Independent simulation servos; SEED mechanical coupling is not modelled",
                "Servo gains and force limits are estimates, not hardware specifications",
                "Pen remains rigidly attached to thumb, with pen contact disabled",
                "Existing mesh collision shapes are not validated against real clearance",
                "Original IK reference is joint-clamped and velocity-limited; path changes",
                "Acceleration and hardware sign/offset mapping are not certified",
            ],
            "initial_joint_clamps": self.initial_clipped,
            "reference_joint_limit_violations": sorted(self.reference_violations),
            "max_tracking_error_rad": dict(zip(self.names, self.max_error.tolist())),
            "max_tracking_error_time_s": dict(zip(self.names, self.max_error_time.tolist())),
            "max_tracking_error_phase": dict(zip(self.names, self.max_error_phase)),
            "max_actual_to_plan_error_rad": dict(zip(self.names, self.max_plan_error.tolist())),
            "max_command_to_plan_error_rad": dict(zip(self.names, self.max_command_lag.tolist())),
            "max_reference_step_rad": dict(zip(self.names, self.max_reference_step.tolist())),
            "rate_limited_control_steps": self.limiter_steps,
            "joint_saturation_fraction": (self.joint_saturation / max(1, self.steps)).tolist(),
            "max_actual_speed_rad_s": dict(zip(self.names, self.max_speed.tolist())),
            "saturation_fraction": (self.saturation / max(1, self.steps)).tolist(),
            "max_contact_penetration_m": self.max_penetration,
            "worst_contact_bodies": self.worst_contact,
            "worst_contact_time_s": self.worst_contact_time,
            "worst_contact_phase": self.worst_contact_phase,
            "initial_mesh_overlap_pairs": [list(pair) for pair in sorted(self.initial_overlaps)],
            "reference_time_scale": self.time_scale,
            "reference_duration_s": self.reference_duration,
            "physical_gesture_duration_s": self.duration,
            "stretched_phases": [{"start_norm": a, "end_norm": b, "time_scale": s}
                                  for a, b, s in self.stretched_phases],
            "max_acceleration_limit_rad_s2": self.max_acceleration_limit,
            "max_actual_acceleration_rad_s2": dict(zip(self.names, self.max_acceleration.tolist())),
            "max_actual_acceleration_change_rad_s3": dict(zip(self.names, (self.max_acceleration_change / self.dt).tolist())),
            "max_command_acceleration_rad_s2": dict(zip(self.names, plan_acc.tolist())),
            "max_growth_of_initial_overlap_m": self.max_overlap_growth,
            "initial_overlap_growth_by_pair_m": {" / ".join(k): v for k, v in self.overlap_growth_by_pair.items()},
            "min_secret_right_palm_to_pen_distance_m": (None if not math.isfinite(self.min_secret_palm_pen_distance)
                                                         else self.min_secret_palm_pen_distance),
            "samples": self.samples,
        }

    def export_command_csv(self, path, completed, force=False):
        """Simulation joint coordinates only; never assert a hardware mapping."""
        report = self.report(completed)
        if not report["simulation_checks_passed"]:
            if not force:
                raise ValueError("CSV diblokir: " + "; ".join(report["validation_failures"]))
            print("PERINGATAN: CSV BELUM TERVALIDASI. Hanya untuk analisis simulasi; bukan perintah robot.")
        with Path(path).open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["time_s"] + ["sim_rad:" + name for name in self.names])
            writer.writerows(self.command_samples)


def run_physics_preview(duration=36.0, headless=False, export=None, settle=2.0, export_csv=None,  max_speed=0.3, force_csv=False):
    if not math.isfinite(settle) or settle < 0:
        raise ValueError("settle must be finite and nonnegative")
    if export is not None and Path(export).exists():
        raise FileExistsError("Export already exists; choose a new filename: " + str(export))
    if export_csv is not None and Path(export_csv).exists():
        raise FileExistsError("CSV already exists: " + str(export_csv))
    sim = PhysicsIKPreview(duration, max_speed)
    sim.prepare_start(settle)
    print("PHYSICS: {} aktuator simulasi, mj_step 500 Hz, IK 125 Hz, gravitasi aktif".format(sim.model.nu))
    print("Awal disetel {:.1f} s sebelum trik; parameter servo masih perkiraan.".format(sim.startup_settle_s))
    viewer = None
    completed = False
    error = None
    try:
        if not headless:
            import mujoco.viewer
            viewer = mujoco.viewer.launch_passive(sim.model, sim.data)
            viewer.cam.lookat = [0.12, 0.0, 0.62]
            viewer.cam.distance = 1.45
            viewer.cam.azimuth = 180
            viewer.cam.elevation = -2
        wall_start = time.monotonic()
        final_step = math.ceil((sim.duration + settle) / sim.dt)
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
    if export is not None:
        with Path(export).open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, allow_nan=False)
        print("Laporan fisika tersimpan:", export)
    worst = max(report["max_tracking_error_rad"], key=report["max_tracking_error_rad"].get)
    print("Selesai={} | error tracking terbesar {}: {:.1f} deg | penetrasi kontak: {:.1f} mm".format(
        completed, worst, math.degrees(report["max_tracking_error_rad"][worst]),
        report["max_contact_penetration_m"] * 1000))
    print("Joint referensi melewati limit model:", ", ".join(report["reference_joint_limit_violations"]) or "tidak ada")
    print("Validasi simulasi:", "LULUS" if report["simulation_checks_passed"] else "BELUM LULUS")
    print("Limiter aktif: {} tick; deviasi command/rencana maksimum: {:.4f} rad".format(sim.limiter_steps, max(sim.max_command_lag)))
    print("Joint saturasi:", ", ".join(sorted(set(sim.names[sim.actuator_joints[i]] for i in np.flatnonzero(sim.saturation)) | set(np.array(sim.names)[sim.joint_saturation > 0]))) or "tidak ada")
    print("Pasangan kontak terburuk:", report["worst_contact_bodies"])
    print("Waktu/fase kontak terburuk:", report["worst_contact_time_s"], report["worst_contact_phase"])
    if error:
        raise RuntimeError(error)
    if export_csv is not None:
        sim.export_command_csv(export_csv, completed, force_csv)
        print("CSV command simulasi 8 ms:", export_csv, "(belum dipetakan ke robot)")
    return report


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Vanishing Pen: actuator-driven physics preview (no robot output)")
    parser.add_argument("--kinematic", action="store_true", help="Use the original qpos animation")
    parser.add_argument("--headless", action="store_true", help="Run physics without a viewer")
    parser.add_argument("--duration", type=float, default=36.0, help="Reference trick duration in seconds")
    parser.add_argument("--settle", type=float, default=2.0, help="Additional physics settling time")
    parser.add_argument("--export", type=Path, help="Write a NEW diagnostic JSON, not a robot motor plan")
    parser.add_argument("--export-csv", type=Path, help="Export 8 ms simulation commands ONLY if all simulation checks pass; not robot coordinates")
    parser.add_argument("--force-csv", action="store_true",
                        help="Write a clearly unvalidated simulation CSV despite failed checks; never robot-ready")
    parser.add_argument("--max-speed", type=float, default=0.3,
                        help="Batas kecepatan perintah tiap sendi (rad/s): datasheet x margin")
    args = parser.parse_args()
    if args.kinematic:
        if args.headless or args.export or args.export_csv or args.force_csv:
            parser.error("--headless and exports require physics mode")
        xml_path = Path(__file__).resolve().parents[1] / "Asset/upper_thormang_assets/thormang3_upperbody_scene_revised.xml"
        run_clean_viewer_with_coordinates(str(xml_path))
    else:
        try:
            report = run_physics_preview(args.duration, args.headless, args.export, args.settle, args.export_csv, args.max_speed, args.force_csv)
            if args.headless and not report["simulation_checks_passed"]:
                parser.exit(2, "Simulasi berjalan, tetapi pemeriksaan trajektori/model belum lulus.\n")
        except (ValueError, RuntimeError, OSError) as exc:
            parser.exit(1, "Preview gagal: {}\n".format(exc))
