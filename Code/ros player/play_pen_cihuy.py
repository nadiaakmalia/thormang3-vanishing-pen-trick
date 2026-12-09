#!/usr/bin/env python2
# -*- coding: utf-8 -*-
"""MPC player for the cihuy 12-motor simulation-based trial.

Default is an offline check. --execute uses the existing play_pen_v21 safety
checks and commands only eight arm motors plus four left finger-flex motors.
--trial-start plays the 18-second approach to presentation. A separate
--execute invocation begins the 35-second gesture at the presentation pose.
"""
from __future__ import print_function

import argparse
import os
import sys

import play_pen_v21

ROOT = os.path.dirname(os.path.abspath(__file__))
START_CSV = os.path.join(ROOT, 'cs.csv')
START_PROFILE = os.path.join(ROOT, 'cs.json')
TRICK_CSV = os.path.join(ROOT, 'c40.csv')
TRICK_PROFILE = os.path.join(ROOT, 'c40.json')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trial-start', action='store_true',
                        help='Mainkan pendekatan 18 s dari pose awal robot ke presentasi')
    parser.add_argument('--approach-start', action='store_true',
                        help='Dekati frame awal cs.csv, maksimum 5 derajat per uji lengan')
    parser.add_argument('--execute', action='store_true',
                        help='Kirim ke robot setelah semua preflight lolos')
    parser.add_argument('--prepare-left', action='store_true',
                        help='Siapkan 4 jari kiri pada frame awal CSV')
    parser.add_argument('--hold-left-wrist-snapshot',
                        help='Opsional: tahan 4 motor wrist/jempol samping kiri pada snapshot terukur; perlu manager v23')
    parser.add_argument('--slow', type=float, default=1.0)
    args = parser.parse_args()
    if args.prepare_left and not args.execute:
        parser.error('--prepare-left perlu --execute')
    if args.prepare_left and args.trial_start:
        parser.error('--prepare-left terpisah dari --trial-start')
    if args.approach_start and (not args.execute or args.trial_start or
                                args.prepare_left or args.hold_left_wrist_snapshot):
        parser.error('--approach-start perlu --execute dan dijalankan terpisah')
    if args.prepare_left and args.hold_left_wrist_snapshot:
        parser.error('--hold-left-wrist-snapshot hanya untuk playback, bukan --prepare-left')
    csv_path = START_CSV if args.trial_start or args.prepare_left or args.approach_start else TRICK_CSV
    profile_path = START_PROFILE if args.trial_start or args.prepare_left or args.approach_start else TRICK_PROFILE
    if not os.path.isfile(csv_path) or not os.path.isfile(profile_path):
        parser.error('CSV/profil cihuy belum disalin ke folder player ini')
    print('CIHUY: %s; 12 motor; lengan memakai lintasan V22c, '
          'timing/jarak fisik masih uji; wrist dan flip jempol samping belum ikut' %
          ('langkah kecil ke awal cs.csv' if args.approach_start else
           'trial-start 18 s ke presentasi' if args.trial_start else
           'siapkan 4 jari awal' if args.prepare_left else
           'gerak 35 s dari presentasi'))
    argv = ['--play', csv_path, '--profile', profile_path, '--trial-left',
            '--slow', str(args.slow)]
    if args.prepare_left:
        argv.append('--prepare-left')
    if args.approach_start:
        argv.append('--approach-start')
    if args.hold_left_wrist_snapshot:
        argv.extend(['--hold-left-wrist-snapshot', args.hold_left_wrist_snapshot])
    if not args.trial_start and not args.prepare_left and not args.approach_start:
        argv.append('--matched-start-fast')
    if args.execute:
        argv.append('--execute')
    play_pen_v21.main(argv)


if __name__ == '__main__':
    try:
        main()
    except (ValueError, RuntimeError) as exc:
        print('DITOLAK:', exc, file=sys.stderr)
        sys.exit(1)
