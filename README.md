# THORMANG3 Vanishing Pen Trick

A "vanishing pen" magic trick performed by the ROBOTIS THORMANG3 upper body with
Seed Robotics RH8D hands. The motion is designed in MuJoCo with keyposes and
inverse kinematics, validated in a physics simulation, and played back on the
real robot through ROS 1 Kinetic.

Developed at the ERC Lab, National Taiwan Normal University (NTNU), during the
TEEP internship program (August 2026 – January 2027).

## Repository structure

```
.
├── Asset/
│   ├── left_hand/
│   ├── right_hand/
│   └── upper_thormang_assets/
│       ├── meshes/
│       ├── thormang3_upperbody_scene_revised.xml
│       └── thormang3_upperbody_physics.xml
├── Code/
│   ├── vanishing_pen_ik_v18.py
│   ├── vanishingpen_cihuy.py
│   └── ros_player/
│       ├── play_pen_cihuy.py
│       ├── play_pen_v21.py
│       ├── cs.csv, cs.json
│       └── c40.csv, c40.json
├── requirements.txt
└── README.md
```

## File description

### Simulation (laptop/PC, Python 3 + MuJoCo)

- `Code/vanishingpen_cihuy.py` : the trick as performed on the robot. Start here.
- `Code/vanishing_pen_ik_v18.py` : the base choreography (keyposes, interpolation,
  inverse kinematics), used by `vanishingpen_cihuy.py`.
- `thormang3_upperbody_scene_revised.xml` : the robot model on its stand with the pen.
- `thormang3_upperbody_physics.xml` : the same model with motors added.
- `meshes/`, `left_hand/`, `right_hand/` : 3D shapes of the body, arms, and hands.

### Deployment (robot MPC, Ubuntu 16.04 + Python 2.7 + ROS 1 Kinetic)

- `Code/ros_player/play_pen_cihuy.py` : the only script you run on the robot.
- `Code/ros_player/play_pen_v21.py` : the ROS node that sends the trajectory to
  the motors; called by `play_pen_cihuy.py`.
- `cs.csv` + `cs.json` : start pose → presentation pose (18 s) and its safety limits.
- `c40.csv` + `c40.json` : main trick (35 s) and its safety limits.

## Running the simulation

```bash
git clone https://github.com/nadiaakmalia/thormang3-vanishing-pen-trick.git
cd thormang3-vanishing-pen-trick
pip install -r requirements.txt

python3 Code/vanishingpen_cihuy.py              # run the trick in the MuJoCo viewer
python3 Code/vanishingpen_cihuy.py --headless   # run without a viewer and print the validation result
```

To only look at the robot model:

```bash
python3 -m mujoco.viewer --mjcf=Asset/upper_thormang_assets/thormang3_upperbody_scene_revised.xml
```

## Running on the real robot

### Setting up the MPC

1. Install ROS 1 Kinetic on Ubuntu 16.04.
2. Install and build the THORMANG3 MPC packages by following the
   [ROBOTIS e-Manual](https://emanual.robotis.com/docs/en/platform/thormang3/getting_started/).
   This robot uses `thormang3_manager` (DYNAMIXEL PRO version).
3. Modify `thormang3_manager` so that it also reads and commands the RH8D hands.
   The modified manager is not included in this repository.

### Running the trick

1. Turn on the actuator power, then start the modified manager on the MPC:

   ```bash
   sudo bash
   roslaunch thormang3_manager thormang3_manager.launch
   ```

2. In another terminal, copy `Code/ros_player/` to the MPC and run from that folder:

   ```bash
   python2 play_pen_cihuy.py                              # offline check only
   python2 play_pen_cihuy.py --approach-start --execute   # move the arms to the start pose (repeat until close)
   python2 play_pen_cihuy.py --prepare-left --execute     # set the left fingers
   python2 play_pen_cihuy.py --trial-start --execute      # play cs.csv (18 s)
   python2 play_pen_cihuy.py --execute                    # play c40.csv (35 s)
   ```
```

## Acknowledgements

ERC Lab, NTNU — Prof. Jacky Baltes (supervisor) 
Robot assets from ROBOTIS and Seed Robotics, via
[peterwu1007/thormang3-ball-balancing-PPO](https://github.com/peterwu1007/thormang3-ball-balancing-PPO).

## Demo videos

- Simulation: https://drive.google.com/file/d/1CNoqw1D8Hdbqgo3AtdxB0BDUP7aoAJ8H/view?usp=drive_link
- Real robot: https://drive.google.com/file/d/1bktwG7hAsVWzz7ObydqKLe8GcB08Mmk6/view?usp=drive_link
