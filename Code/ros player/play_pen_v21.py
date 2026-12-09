#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""Playback of a *calibrated* 24-motor robot_rad CSV on ROS Kinetic.

Default is an offline CSV check. No ROS import or motor command is made until
--execute. This deliberately rejects partial/candidate V21 worksheets.

--trial-left accepts a separate 12-motor CSV: eight previously tested arm
motors plus four left-hand flex motors. It does not command either wrist,
thumb adduction, or the right hand. This is a supervised motor trial, not a
validated full trick. The CSV and profile jointly determine the permitted
playback speed.

--trial-left --fingers-only uses the same CSV/profile to test the four left
finger motors while leaving both arms untouched.

  python2 play_pen_v21.py --play full_v21_robot_rad.csv
  python2 play_pen_v21.py --play full_v21_robot_rad.csv --profile v21_verified.json
  python2 play_pen_v21.py --play full_v21_robot_rad.csv --profile v21_verified.json --execute

The JSON profile format is documented by --profile-template. A profile is
bound to the exact CSV SHA256; every motor needs measured limits and a verified
sim-to-robot mapping. This player does not infer or invent that mapping.
"""
from __future__ import print_function

import argparse
import csv
import hashlib
import json
import math
import sys
import time


ARMS = (
    'l_arm_sh_p1', 'l_arm_sh_r', 'l_arm_sh_p2', 'l_arm_el_y',
    'r_arm_sh_p1', 'r_arm_sh_r', 'r_arm_sh_p2', 'r_arm_el_y',
)
SEED = (
    'l_arm_wr_r', 'l_arm_wr_y', 'l_arm_wr_p',
    'r_arm_wr_r', 'r_arm_wr_y', 'r_arm_wr_p',
    'l_arm_thumb_y', 'l_arm_thumb_p', 'l_arm_index_p',
    'l_arm_middle_p', 'l_arm_finger45_p',
    'r_arm_thumb_y', 'r_arm_thumb_p', 'r_arm_index_p',
    'r_arm_middle_p', 'r_arm_finger45_p',
)
ALL = ARMS + SEED
LEFT_FLEX = ('l_arm_thumb_p', 'l_arm_index_p', 'l_arm_middle_p', 'l_arm_finger45_p')
LEFT_OTHER_FLEX = LEFT_FLEX[1:]
TRIAL_LEFT = ARMS + LEFT_FLEX
LEFT_HAND = ('l_arm_wr_r', 'l_arm_wr_y', 'l_arm_wr_p', 'l_arm_thumb_y') + LEFT_FLEX
LEFT_WRIST_HOLD = ('l_arm_wr_r', 'l_arm_wr_y', 'l_arm_wr_p', 'l_arm_thumb_y')
LEFT_WRIST_CURRENT = ('l_arm_wr_r', 'l_arm_wr_p')
TRIAL_LEFT_HAND = ARMS + LEFT_HAND
ARM_RATE = 100.0           # arms.robot control_cycle is 10 ms
SEED_STRIDE = 10           # send Seed every 100 ms, not every controller tick
START_MAX_DELTA = math.radians(5.0)
START_RAMP_SECONDS = 5.0
FEEDBACK_MAX_AGE = 0.5


def is_finite(value):
    return not math.isnan(value) and not math.isinf(value)


def finite_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and is_finite(value)


def csv_sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                return h.hexdigest()
            h.update(chunk)


def load_left_wrist_hold(path):
    """Use a read-only snapshot as an absolute hold, never as a trajectory."""
    import yaml
    with open(path, 'r') as stream:
        data = yaml.safe_load(stream)
    pose = data.get('ini_pose') if isinstance(data, dict) else None
    if not isinstance(pose, dict):
        raise ValueError('Snapshot Seed perlu ini_pose')
    hold = {}
    for name in LEFT_WRIST_HOLD:
        degrees = pose.get(name)
        if not finite_number(degrees) or not -178.0 < degrees < 178.0:
            raise ValueError('Pose wrist tidak valid/terlalu dekat ujung: ' + name)
        hold[name] = math.radians(degrees)
    return hold


def load_csv(path, trial_left=False, trial_left_hand=False):
    expected_names = (TRIAL_LEFT_HAND if trial_left_hand else
                      TRIAL_LEFT if trial_left else ALL)
    with open(path, 'r') as stream:
        reader = csv.reader(stream)
        header = next(reader, None)
        if not header or header[0] != 'time_s' or len(header) != len(expected_names)+1:
            raise ValueError('CSV perlu time_s + tepat %d motor' % len(expected_names))
        expected = {'robot_rad:' + n for n in expected_names}
        if set(header[1:]) != expected or len(set(header[1:])) != len(expected_names):
            raise ValueError('CSV harus punya tepat %d nama robot_rad; kolom UNMAPPED/CANDIDATE ditolak' % len(expected_names))
        names = [h[len('robot_rad:'):] for h in header[1:]]
        times, positions = [], []
        for line, row in enumerate(reader, 2):
            if len(row) != len(expected_names)+1:
                raise ValueError('Baris %d: kolom kosong atau jumlah kolom salah' % line)
            try:
                values = [float(v) for v in row]
            except ValueError:
                raise ValueError('Baris %d: nilai bukan angka' % line)
            if not all(is_finite(v) for v in values):
                raise ValueError('Baris %d: nilai NaN/Inf' % line)
            if times and values[0] <= times[-1]:
                raise ValueError('Baris %d: waktu tidak meningkat' % line)
            times.append(values[0])
            positions.append(values[1:])
    if len(times) < 2:
        raise ValueError('CSV perlu sedikitnya dua sampel')
    return names, times, positions


def load_profile(path, csv_hash, names, times, positions, slow):
    with open(path, 'r') as stream:
        data = json.load(stream)
    if not isinstance(data, dict) or data.get('csv_sha256') != csv_hash:
        raise ValueError('Profile tidak terikat ke SHA256 CSV ini')
    joints = data.get('joints')
    if not isinstance(joints, dict) or set(joints) != set(names):
        raise ValueError('Profile harus memuat tepat %d motor CSV' % len(names))
    required = ('min_rad', 'max_rad', 'max_rate_rad_s',
                'command_velocity_rad_s', 'command_effort',
                'max_tracking_error_rad')
    for index, name in enumerate(names):
        p = joints[name]
        if not isinstance(p, dict) or p.get('mapping_verified') is not True:
            raise ValueError('Mapping belum diverifikasi: ' + name)
        if any(not finite_number(p.get(key)) for key in required):
            raise ValueError('Profil numerik belum lengkap: ' + name)
        lo, hi = p['min_rad'], p['max_rad']
        if not lo < hi or not 0 < p['max_rate_rad_s'] <= p['command_velocity_rad_s']:
            raise ValueError('Batas motor tidak valid: ' + name)
        tracking_limit = 0.10 if name in SEED else 0.15
        if not 0 < p['max_tracking_error_rad'] <= tracking_limit or p['command_effort'] < 0:
            raise ValueError('Tracking/effort tidak valid: ' + name)
        if name in SEED and (lo < -math.pi - 1e-5 or hi > math.pi + 1e-5):
            raise ValueError('Batas Seed melebihi encoder 12 bit: ' + name)
        last = positions[0][index]
        peak = 0.0
        for i in range(len(times)):
            v = positions[i][index]
            if not lo <= v <= hi:
                raise ValueError('Target di luar batas %s pada baris %d' % (name, i + 2))
            if i:
                peak = max(peak, abs(v - last) / ((times[i] - times[i-1]) * slow))
            last = v
        if peak > p['max_rate_rad_s'] + 1e-9:
            raise ValueError('Laju CSV %.3f > batas %.3f rad/s: %s' %
                             (peak, p['max_rate_rad_s'], name))
    return joints


def print_template(path, names):
    template = {'csv_sha256': csv_sha256(path), 'joints': {}}
    for name in names:
        template['joints'][name] = {
            'mapping_verified': False,
            'min_rad': None, 'max_rad': None, 'max_rate_rad_s': None,
            'command_velocity_rad_s': None, 'command_effort': None,
            'max_tracking_error_rad': None,
        }
    print(json.dumps(template, indent=2, sort_keys=True))


def quintic(a):
    a = max(0.0, min(1.0, a))
    return 10*a**3 - 15*a**4 + 6*a**5


def interpolate(times, positions, tau):
    if tau <= times[0]:
        return positions[0][:]
    if tau >= times[-1]:
        return positions[-1][:]
    lo, hi = 0, len(times)-1
    while hi-lo > 1:
        mid = (lo+hi)//2
        if times[mid] <= tau:
            lo = mid
        else:
            hi = mid
    fraction = (tau-times[lo])/(times[hi]-times[lo])
    return [a+(b-a)*fraction for a,b in zip(positions[lo], positions[hi])]


def prepare_left(names, positions, joints, selected_flex=LEFT_FLEX):
    """Move selected left flex motors to the CSV first frame."""
    import rospy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from robotis_controller_msgs.srv import GetJointModule

    rospy.init_node('vanishing_pen_prepare_left')
    state = {'positions': {}, 'received': 0.0,
             'goals': {}, 'goals_received': 0.0}

    def on_state(msg):
        if len(msg.name) == len(msg.position) and all(is_finite(v) for v in msg.position):
            state['positions'] = dict(zip(msg.name, msg.position))
            state['received'] = time.time()

    def on_goal(msg):
        if len(msg.name) == len(msg.position) and all(is_finite(v) for v in msg.position):
            state['goals'] = dict(zip(msg.name, msg.position))
            state['goals_received'] = time.time()

    rospy.Subscriber('/robotis/present_joint_states', JointState, on_state, queue_size=1)
    rospy.Subscriber('/robotis/goal_joint_states', JointState, on_goal, queue_size=1)
    pub = rospy.Publisher('/robotis/set_joint_states', JointState, queue_size=1)
    mode = rospy.Publisher('/robotis/set_control_mode', String, queue_size=1)

    def snapshot():
        if time.time()-state['received'] > FEEDBACK_MAX_AGE:
            raise RuntimeError('Feedback ROS hilang/basi')
        if any(n not in state['positions'] for n in selected_flex):
            raise RuntimeError('Feedback jari kiri tidak lengkap')
        return state['positions'].copy()

    def goal_snapshot():
        if time.time()-state['goals_received'] > FEEDBACK_MAX_AGE:
            raise RuntimeError('Feedback target manager hilang/basi')
        if any(n not in state['goals'] for n in selected_flex):
            raise RuntimeError('Feedback target manager tidak lengkap')
        return state['goals'].copy()

    deadline = time.time()+10.0
    while not rospy.is_shutdown() and time.time() < deadline:
        try:
            current = snapshot()
            break
        except RuntimeError:
            rospy.sleep(0.1)
    else:
        raise RuntimeError('Feedback jari kiri tidak tersedia')

    if rospy.get_param('/seed_joint_commands_enabled', False) is not True:
        raise RuntimeError('Manager belum mengaktifkan perintah Seed')
    rospy.wait_for_service('/robotis/get_present_joint_ctrl_modules', timeout=5.0)
    response = rospy.ServiceProxy('/robotis/get_present_joint_ctrl_modules', GetJointModule)(list(selected_flex))
    modules = dict(zip(response.joint_name, response.module_name))
    if any(modules.get(n) != 'none' for n in selected_flex):
        raise RuntimeError('Control module jari kiri bukan none')

    target = {n: positions[0][names.index(n)] for n in selected_flex}
    for n in selected_flex:
        if not joints[n]['min_rad'] <= current[n] <= joints[n]['max_rad']:
            raise RuntimeError('Posisi jari kiri di luar batas profil: '+n)
    worst = max(selected_flex, key=lambda n: abs(target[n]-current[n]))
    delta = abs(target[worst]-current[worst])
    duration = max(3.0, 1.875*delta/0.10)
    print('Membuka %d motor jari kiri menuju frame awal; maksimum %.1f derajat, %.1f s' %
          (len(selected_flex), math.degrees(delta), duration))
    deadline = time.time()+5.0
    while pub.get_num_connections() == 0 or mode.get_num_connections() == 0:
        if time.time() > deadline or rospy.is_shutdown():
            raise RuntimeError('Subscriber manager belum siap')
        time.sleep(0.05)
    mode.publish(String('MotionModuleMode'))
    rospy.sleep(1.0)
    start = time.time()
    rate = rospy.Rate(10.0)
    while not rospy.is_shutdown():
        elapsed = time.time()-start
        s = quintic(elapsed/duration)
        goal = {n: (1-s)*current[n]+s*target[n] for n in selected_flex}
        measured = snapshot()
        for n in selected_flex:
            error = abs(goal[n]-measured[n])
            if error > joints[n]['max_tracking_error_rad']:
                raise RuntimeError('Buka jari tertinggal t=%.2f s: %s target=%.4f present=%.4f selisih=%.4f rad' %
                                   (elapsed, n, goal[n], measured[n], error))
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = list(selected_flex)
        msg.position = [float(goal[n]) for n in selected_flex]
        msg.velocity = [float(joints[n]['command_velocity_rad_s']) for n in selected_flex]
        msg.effort = [float(joints[n]['command_effort']) for n in selected_flex]
        pub.publish(msg)
        if elapsed >= duration:
            rospy.sleep(0.5)
            measured = snapshot()
            manager_goals = goal_snapshot()
            remaining = {n: abs(target[n]-measured[n]) for n in selected_flex}
            worst = max(selected_flex, key=remaining.get)
            unaccepted = {n: abs(target[n]-manager_goals[n]) for n in selected_flex}
            worst_goal = max(selected_flex, key=unaccepted.get)
            if unaccepted[worst_goal] > math.radians(2.0):
                raise RuntimeError('Manager tidak menerima target frame awal: %s target=%.4f goal_manager=%.4f rad' %
                                   (worst_goal, target[worst_goal], manager_goals[worst_goal]))
            if remaining[worst] > math.radians(2.0):
                raise RuntimeError('Jari belum sampai frame awal: %s selisih %.2f derajat' %
                                   (worst, math.degrees(remaining[worst])))
            print('Jari kiri di frame awal; selisih maksimum %.2f derajat' %
                  math.degrees(remaining[worst]))
            return
        rate.sleep()
    raise RuntimeError('ROS shutdown saat membuka jari')


def build_approach_start(names, first, current, joints):
    """Make one bounded arm step while holding the current finger positions."""
    active_arms = tuple(n for n in names if n in ARMS)
    for n in active_arms:
        if not joints[n]['min_rad'] <= current[n] <= joints[n]['max_rad']:
            raise RuntimeError('Posisi lengan sekarang di luar batas profil: '+n)
    arm_delta = {n: first[names.index(n)] - current[n] for n in active_arms}
    worst_arm = max(active_arms, key=lambda n: abs(arm_delta[n]))
    largest = abs(arm_delta[worst_arm])
    if largest <= math.radians(1.0):
        return None, None, None, worst_arm, largest
    scale = min(1.0, math.radians(5.0) / largest)
    endpoint = {n: current[n] + scale * arm_delta[n] for n in active_arms}
    for n in active_arms:
        if not joints[n]['min_rad'] <= endpoint[n] <= joints[n]['max_rad']:
            raise RuntimeError('Langkah menuju awal di luar batas profil: '+n)
    times = [0.1 * i for i in range(101)]
    positions = [[current[n] + quintic(i / 100.0) *
                  (endpoint[n] - current[n]) if n in active_arms else current[n]
                  for n in names] for i in range(101)]
    return times, positions, endpoint, worst_arm, largest


def execute(names, times, positions, joints, slow, trial_seed_error_limit=None,
            left_wrist_hold=None, matched_start_fast=False,
            approach_start=False):
    import rospy
    from sensor_msgs.msg import JointState
    from std_msgs.msg import String
    from robotis_controller_msgs.srv import GetJointModule

    rospy.init_node('vanishing_pen_v21_player', disable_signals=False)
    active_arms = tuple(n for n in names if n in ARMS)
    active_seed = tuple(n for n in names if n in SEED and not approach_start)
    if left_wrist_hold is not None:
        hold_names = tuple(left_wrist_hold)
        active_seed += hold_names
        # A static pose does not need a sim mapping. All four goals come from
        # the measured snapshot, and the controller's 0.10 rad gate still applies.
        joints = dict(joints)
        for n in hold_names:
            joints[n] = {'command_velocity_rad_s': 0.23,
                         'command_effort': 0.0,
                         'max_tracking_error_rad': 0.08,
                         'min_rad': -math.pi,
                         'max_rad': math.pi}
    state = {'positions': {}, 'received': 0.0}
    def on_state(msg):
        if len(msg.name) == len(msg.position) and all(is_finite(v) for v in msg.position):
            state['positions'] = dict(zip(msg.name, msg.position))
            state['received'] = time.time()
    rospy.Subscriber('/robotis/present_joint_states', JointState, on_state, queue_size=1)
    pub = rospy.Publisher('/robotis/set_joint_states', JointState, queue_size=10)
    mode = rospy.Publisher('/robotis/set_control_mode', String, queue_size=1)

    def snapshot():
        if time.time()-state['received'] > FEEDBACK_MAX_AGE:
            raise RuntimeError('Feedback ROS hilang/basi')
        if any(n not in state['positions'] for n in names+list(left_wrist_hold if left_wrist_hold else ())):
            raise RuntimeError('Feedback ROS tidak memuat semua motor CSV')
        return state['positions'].copy()

    if left_wrist_hold is not None:
        # The v23 manager polls every left Seed motor about once per 0.1 s.
        rospy.sleep(2.0)
    deadline = time.time()+10.0
    while not rospy.is_shutdown() and time.time() < deadline:
        try:
            current = snapshot()
            break
        except RuntimeError:
            rospy.sleep(0.1)
    else:
        raise RuntimeError('Manager tidak memberi feedback lengkap dalam 10 s')

    if active_seed and rospy.get_param('/seed_joint_commands_enabled', False) is not True:
        raise RuntimeError('Manager belum mengaktifkan perintah Seed')
    if (left_wrist_hold is not None or set(active_seed) == set(LEFT_HAND)) and rospy.get_param(
            '/seed_left_hand_priority_reads', False) is not True:
        raise RuntimeError('Manager belum memprioritaskan feedback delapan motor tangan kiri')
    if left_wrist_hold is not None and rospy.get_param(
            '/seed_left_hand_priority_supported', False) is not True:
        raise RuntimeError('Manager v23 untuk hold wrist belum aktif')
    if 'r_arm_wr_r' in names:
        if rospy.get_param('/seed_id9_command_supported', False) is not True:
            raise RuntimeError('Manager belum mendukung perintah wrist roll kanan ID9')
        if rospy.get_param('/seed_id9_commands_enabled', False) is not True:
            raise RuntimeError('Perintah ID9 belum diaktifkan setelah uji fisik')
    rospy.wait_for_service('/robotis/get_present_joint_ctrl_modules', timeout=5.0)
    response = rospy.ServiceProxy('/robotis/get_present_joint_ctrl_modules', GetJointModule)(list(names)+list(left_wrist_hold if left_wrist_hold else ()))
    modules = dict(zip(response.joint_name, response.module_name))
    if any(modules.get(n) != 'none' for n in names+list(left_wrist_hold if left_wrist_hold else ())):
        raise RuntimeError('Ada motor yang control module-nya bukan none')
    if left_wrist_hold is not None:
        for n in left_wrist_hold:
            if left_wrist_hold[n] is None:
                if not -math.pi + math.radians(2) < current[n] < math.pi - math.radians(2):
                    raise RuntimeError('Wrist terlalu dekat ujung encoder: ' + n)
                left_wrist_hold[n] = current[n]
            elif abs(current[n]-left_wrist_hold[n]) > math.radians(2.0):
                raise RuntimeError('Wrist berubah >2 derajat sejak snapshot: '+n)
        print('Wrist kiri ditahan pada posisi feedback: ' +
              ', '.join('%s=%.3f rad' % (n, left_wrist_hold[n]) for n in left_wrist_hold))
    if approach_start:
        # Only move the eight arm joints. Equal scaling retains the direction
        # of the joint-space approach; each invocation advances at most 5 deg.
        times, positions, endpoint, worst_arm, largest = build_approach_start(
            names, positions[0], current, joints)
        if times is None:
            print('Lengan sudah dekat frame awal CSV (maks %.2f deg)' % math.degrees(largest))
            return
        matched_start_fast = True
        print('Menuju awal CSV: langkah maksimum 5 deg selama 10 s; sisa awal %.2f deg di %s' %
              (math.degrees(largest), worst_arm))
    delta = {n: abs(positions[0][names.index(n)]-current[n]) for n in names}
    worst = max(delta, key=delta.get)
    if delta[worst] > START_MAX_DELTA:
        raise RuntimeError('Pose awal beda %.1f derajat di %s; tidak bergerak' %
                           (math.degrees(delta[worst]), worst))
    print('PREFLIGHT OK: pose awal beda maksimum %.2f derajat di %s' %
          (math.degrees(delta[worst]), worst))
    ramp_seconds = (0.5 if matched_start_fast and delta[worst] <= 0.01
                    else START_RAMP_SECONDS)
    if matched_start_fast and ramp_seconds == START_RAMP_SECONDS:
        print('Pose awal bergeser >0.01 rad; transisi standar 5 s dipakai')
    for n in names:
        p = joints[n]
        if not p['min_rad'] <= current[n] <= p['max_rad']:
            raise RuntimeError('Posisi sekarang di luar batas terukur: '+n)
        if 1.875*delta[n]/ramp_seconds > p['max_rate_rad_s']:
            raise RuntimeError('Transisi awal terlalu cepat: '+n)
    deadline = time.time()+5.0
    while pub.get_num_connections() == 0 or mode.get_num_connections() == 0:
        if time.time() > deadline or rospy.is_shutdown():
            raise RuntimeError('Subscriber manager belum siap')
        time.sleep(0.05)
    mode.publish(String('MotionModuleMode'))
    rospy.sleep(1.0)
    start = time.time()
    name_index = {n: i for i,n in enumerate(names)}
    def publish(subset, targets):
        msg = JointState()
        msg.header.stamp = rospy.Time.now()
        msg.name = list(subset)
        msg.position = [float(targets[n]) for n in subset]
        msg.velocity = [float(joints[n]['command_velocity_rad_s']) for n in subset]
        msg.effort = [float(joints[n]['command_effort']) for n in subset]
        pub.publish(msg)

    def check(targets, subset, elapsed):
        measured = snapshot()
        for n in subset:
            error = abs(targets[n]-measured[n])
            limit = (trial_seed_error_limit if n in SEED and
                     trial_seed_error_limit is not None else
                     joints[n]['max_tracking_error_rad'])
            if error > limit:
                raise RuntimeError(
                    'Motor tertinggal t=%.2f s: %s target=%.4f rad '
                    'present=%.4f rad selisih=%.4f rad batas=%.4f rad '
                    '(umur pesan ROS %.3f s)' %
                    (elapsed, n, targets[n], measured[n], error, limit,
                     time.time()-state['received']))

    tick = 0
    rate = rospy.Rate(ARM_RATE)
    print('Mulai transisi %.1f s, lalu CSV %.3f s' %
          (ramp_seconds, (times[-1]-times[0])*slow))
    try:
        while not rospy.is_shutdown():
            elapsed = time.time()-start
            if elapsed < ramp_seconds:
                s = quintic(elapsed/ramp_seconds)
                targets = {n: (1-s)*current[n]+s*positions[0][name_index[n]] for n in names}
            else:
                tau = times[0]+(elapsed-ramp_seconds)/slow
                values = interpolate(times, positions, tau)
                targets = {n: values[name_index[n]] for n in names}
            if left_wrist_hold is not None:
                targets.update(left_wrist_hold)
            for n in names:
                if not joints[n]['min_rad'] <= targets[n] <= joints[n]['max_rad']:
                    raise RuntimeError('Target di luar batas: '+n)
            if active_arms:
                check(targets, active_arms, elapsed)
                publish(active_arms, targets)
            if tick % SEED_STRIDE == 0:
                check(targets, active_seed, elapsed)
                publish(active_seed, targets)
            if elapsed >= ramp_seconds+(times[-1]-times[0])*slow:
                if approach_start:
                    measured = snapshot()
                    remaining = {n: abs(endpoint[n]-measured[n]) for n in active_arms}
                    worst_remaining = max(remaining, key=remaining.get)
                    if remaining[worst_remaining] > 0.03:
                        raise RuntimeError('Langkah awal belum tercapai: %s selisih %.2f deg' %
                                           (worst_remaining, math.degrees(remaining[worst_remaining])))
                    print('Langkah awal selesai; cek jarak robot ke besi sebelum mengulang')
                    break
                print('Semua target dikirim; cek pose akhir robot secara fisik')
                break
            tick += 1
            rate.sleep()
    finally:
        # Hold at fresh measured positions before disabling Seed commands.
        try:
            measured = snapshot()
            if active_arms:
                publish(active_arms, {n: measured[n] for n in active_arms})
            if active_seed:
                publish(active_seed, {n: measured[n] for n in active_seed})
                rospy.sleep(0.1)
        except Exception:
            print('Hold tidak terkirim: feedback tidak segar')
        try:
            rospy.set_param('/seed_joint_commands_enabled', False)
            print('Seed command flag OFF; torque mungkin tetap ON')
        except Exception:
            print('Tidak bisa mematikan flag Seed via ROS; gunakan penghentian fisik')


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--play', required=True)
    parser.add_argument('--profile')
    parser.add_argument('--profile-template', action='store_true')
    trial_mode = parser.add_mutually_exclusive_group()
    trial_mode.add_argument('--trial-left', action='store_true',
                            help='Hanya 8 lengan + 4 motor tekuk kiri; pergelangan/jempol samping tidak dikirim')
    trial_mode.add_argument('--trial-left-hand', action='store_true',
                            help='8 lengan + seluruh 8 motor Seed kiri; perlu mapping dan profil terverifikasi')
    parser.add_argument('--fingers-only', action='store_true',
                        help='Uji 4 motor tekuk kiri dari CSV --trial-left; lengan tidak dikirim')
    parser.add_argument('--other-fingers-only', action='store_true',
                        help='Uji 3 motor jari kiri dari CSV; ID104/ID106 tidak dikirim target')
    parser.add_argument('--trial-left-max-seed-error-rad', type=float,
                        help='Uji 12 motor saja: batas tracking jari kiri 0.10-0.12 rad; '
                             'manager tetap membatasi target Seed pada 0.10 rad')
    parser.add_argument('--slow', type=float, default=1.0)
    parser.add_argument('--matched-start-fast', action='store_true',
                        help='Transisi 0.5 s hanya jika pose awal sudah cocok <0.01 rad')
    parser.add_argument('--approach-start', action='store_true',
                        help='Dekati frame awal CSV 5 derajat per uji, hanya 8 lengan')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--prepare-left', action='store_true',
                        help='Buka hanya 4 jari tekuk kiri menuju frame awal CSV')
    parser.add_argument('--hold-left-wrist-snapshot',
                        help='Uji V22b: tahan 3 wrist + jempol samping kiri pada pose snapshot; perlu manager v23')
    parser.add_argument('--hold-left-wrist-current', action='store_true',
                        help='Tahan ID10 roll dan ID14 pitch kiri pada feedback saat playback; perlu manager v23')
    args = parser.parse_args(argv)
    if args.prepare_left and (not args.trial_left or not args.execute):
        parser.error('--prepare-left perlu --trial-left dan --execute')
    if args.fingers_only and (not args.trial_left or args.prepare_left):
        parser.error('--fingers-only perlu --trial-left dan tanpa --prepare-left')
    if args.other_fingers_only and (not args.trial_left or args.fingers_only or
                                    args.hold_left_wrist_snapshot or args.hold_left_wrist_current or
                                    args.approach_start or
                                    args.matched_start_fast):
        parser.error('--other-fingers-only perlu --trial-left dan tanpa mode lain')
    if args.hold_left_wrist_snapshot and (not args.trial_left or args.fingers_only or args.prepare_left):
        parser.error('--hold-left-wrist-snapshot perlu --trial-left playback penuh')
    if args.hold_left_wrist_current and (not args.trial_left or args.fingers_only or
                                         args.prepare_left or args.approach_start or
                                         args.hold_left_wrist_snapshot or args.other_fingers_only):
        parser.error('--hold-left-wrist-current perlu --trial-left playback penuh')
    if args.matched_start_fast and (not args.trial_left or args.prepare_left or args.fingers_only):
        parser.error('--matched-start-fast hanya untuk playback uji 12 motor')
    if args.approach_start and (not args.trial_left or not args.execute or
                                args.prepare_left or args.fingers_only or
                                args.hold_left_wrist_snapshot or args.hold_left_wrist_current):
        parser.error('--approach-start perlu --trial-left --execute, tanpa prepare/fingers/hold-wrist')
    if not is_finite(args.slow) or args.slow < 1.0:
        parser.error('--slow harus >=1 dan finite')
    trial_seed_error_limit = args.trial_left_max_seed_error_rad
    if trial_seed_error_limit is not None:
        if not (args.trial_left or args.trial_left_hand) or args.prepare_left:
            parser.error('--trial-left-max-seed-error-rad hanya untuk playback uji kiri')
        if not is_finite(trial_seed_error_limit) or not 0.10 <= trial_seed_error_limit <= 0.12:
            parser.error('--trial-left-max-seed-error-rad harus antara 0.10 dan 0.12')
    names, times, positions = load_csv(args.play, args.trial_left, args.trial_left_hand)
    digest = csv_sha256(args.play)
    scope = ('uji 3 motor jari kiri' if args.other_fingers_only else
             'uji 4 jari kiri' if args.fingers_only else
             'uji lengan+tangan kiri lengkap' if args.trial_left_hand else
             'uji lengan+jari kiri' if args.trial_left else '24 motor')
    print('CSV %s: %d motor, %d titik, %.3f s, SHA256 %s' %
          (scope,
          len(LEFT_OTHER_FLEX) if args.other_fingers_only else
          len(LEFT_FLEX) if args.fingers_only else len(names),
          len(times), (times[-1]-times[0])*args.slow, digest))
    if args.profile_template:
        print_template(args.play, names)
        return
    if args.execute and not args.profile:
        parser.error('--execute memerlukan --profile terverifikasi')
    joints = load_profile(args.profile, digest, names, times, positions, args.slow) if args.profile else None
    left_wrist_hold = (load_left_wrist_hold(args.hold_left_wrist_snapshot)
                       if args.hold_left_wrist_snapshot else
                       dict((n, None) for n in LEFT_WRIST_CURRENT)
                       if args.hold_left_wrist_current else None)
    if left_wrist_hold is not None:
        print('UJI HOLD WRIST KIRI: %d motor menahan pose; 12 motor mengikuti CSV' %
              len(left_wrist_hold))
    if args.fingers_only or args.other_fingers_only:
        selected_flex = LEFT_OTHER_FLEX if args.other_fingers_only else LEFT_FLEX
        indices = [names.index(n) for n in selected_flex]
        positions = [[row[i] for i in indices] for row in positions]
        names = list(selected_flex)
        if args.other_fingers_only:
            print('FINGERS ONLY: 3 motor jari kiri; tidak mengirim target lengan/jempol ID104/ID106')
        else:
            print('FINGERS ONLY: empat motor tekuk jari kiri; tidak mengirim target lengan')
    if not args.execute:
        print('CHECK ONLY: tidak terhubung ke ROS, tidak mengirim perintah')
        if not args.profile:
            print('Profil mapping belum diberikan; cek laju/batas motor belum dilakukan')
        return
    try:
        if args.prepare_left:
            prepare_left(names, positions, joints,
                         LEFT_OTHER_FLEX if args.other_fingers_only else LEFT_FLEX)
        else:
            if trial_seed_error_limit is not None:
                print('UJI: batas player Seed %.3f rad; manager tetap menolak target '
                      '>0.100 rad dari feedback Seed' % trial_seed_error_limit)
            execute(names, times, positions, joints, args.slow,
                    trial_seed_error_limit, left_wrist_hold,
                    args.matched_start_fast, args.approach_start)
    finally:
        # Also clear the opt-in flag if an early preflight fails, before the
        # playback loop's own cleanup becomes active.
        try:
            import rospy
            rospy.set_param('/seed_joint_commands_enabled', False)
        except Exception:
            print('Tidak bisa memastikan flag Seed OFF; cek rosparam di MPC')


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print('DITOLAK:', exc, file=sys.stderr)
        sys.exit(1)
