# iPhone IMU Sensor Fusion → Robot Arm Control

> Real-time robotics demonstration: Stream IMU data from an iPhone, fuse sensors with a complementary filter, and control a 6-DOF robot arm through inverse kinematics.

---

## Overview

This project demonstrates the fundamental **Sense → Think → Act** loop that powers every robotic system:

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                                                                             │
│   📱 iPhone          🧠 Processing              🤖 Robot Arm               │
│   ─────────          ──────────────             ───────────                 │
│   Accelerometer  →   Sensor Fusion      →      Inverse        →   Joint    │
│   Gyroscope      →   (Complementary     →      Kinematics     →   Motors   │
│                      Filter)                                                │
│                                                                             │
│   [  SENSE  ]        [    THINK    ]           [    ACT    ]               │
│                                                                             │
└─────────────────────────────────────────────────────────────────────────────┘
```

Your iPhone contains the same IMU (Inertial Measurement Unit) sensors found in drones, self-driving cars, and humanoid robots. This project turns your phone into a robot controller.

---

## Features

- **Real-time Sensor Fusion** — Complementary filter combines accelerometer and gyroscope data
- **6-DOF Robot Arm Control** — Kuka IIWA manipulator responds to phone orientation
- **Inverse Kinematics** — Automatic joint angle calculation for target positions
- **Professional Dashboard** — Dark industrial UI with live telemetry
- **Built-in Screen Recording** — One-click recording for demos
- **120Hz Sensor Polling** — Smooth, responsive control

---

## Demo

### The Interface

```
┌──────────────────────────────────────────────────────────────────────────┐
│  iPhone IMU Sensor Fusion                                                │
│  Real-time Robot Arm Control Demo                                        │
├────────────────────────────────┬─────────────────────────────────────────┤
│                                │                                         │
│     SENSOR FUSION              │       ROBOT ARM CONTROL                 │
│     Complementary Filter       │       Inverse Kinematics (Kuka IIWA)    │
│                                │                                         │
│     ┌──────────────────┐       │       ┌──────────────────────────┐      │
│     │                  │       │       │                          │      │
│     │   3D Phone       │       │       │    Robot Arm             │      │
│     │   Visualization  │       │       │    Simulation            │      │
│     │                  │       │       │                          │      │
│     └──────────────────┘       │       └──────────────────────────┘      │
│                                │                                         │
│  ROLL: +12.5°  PITCH: -8.3°   │   TARGET: X:0.52  Y:0.15  Z:0.48       │
│  YAW:  +45.2°                  │   END EFF: X:0.51  Y:0.14  Z:0.47      │
│                                │                                         │
├────────────────────────────────┴─────────────────────────────────────────┤
│  STATUS: CONNECTED    FPS: 60    Phone IP: 192.***.***:80    [⏺ REC]   │
└──────────────────────────────────────────────────────────────────────────┘
```

### Controls

| Phone Movement | Result |
|----------------|--------|
| Tilt forward/back | Arm moves up/down |
| Tilt left/right | Arm moves left/right |
| Rotate flat (yaw) | Arm moves forward/back |

---

## Quick Start

### Prerequisites

- Python 3.8+
- iPhone with [phyphox](https://phyphox.org/) app installed
- Both devices on the same WiFi network

### Installation

```bash
# Clone the repository
cd iphone-sensor-fusion

# Install dependencies
pip install -r requirements.txt
```

### Setup phyphox on iPhone

1. Open **phyphox** app
2. Tap **+** → Create custom experiment
3. Add **Accelerometer (with g)** and **Gyroscope**
4. Set sensor rate to **50 Hz**
5. Save and run the experiment
6. Tap **⋮** menu → **Allow remote access**
7. Note the IP address shown

### Run the Demo

```bash
# Edit the IP address in the file (line 28)
# PHONE_IP = "your.phone.ip.here"

python demo_professional.py
```

---

## Technical Deep Dive

### Why Sensor Fusion?

| Sensor | Measures | Pros | Cons |
|--------|----------|------|------|
| Accelerometer | Gravity direction | Absolute reference, no drift | Noisy, affected by movement |
| Gyroscope | Rotation rate | Smooth, fast response | Drifts over time |
| **Fused** | **Orientation** | **Smooth AND stable** | Best of both worlds |

### The Complementary Filter

```python
# The magic formula
angle = α × (angle + gyro × dt) + (1-α) × accel_angle
#       \_____________________/   \__________________/
#        High-pass (gyro)          Low-pass (accel)
#        Trust short-term          Trust long-term
```

With **α = 0.98**, we trust the gyroscope 98% for quick changes, while the accelerometer slowly corrects drift.

### Inverse Kinematics

The robot arm has 7 joints. Given a target (x, y, z) position, inverse kinematics calculates the angle for each joint:

```
Target Position (x, y, z)  →  IK Solver  →  Joint Angles [θ1, θ2, θ3, θ4, θ5, θ6, θ7]
```

PyBullet uses iterative numerical methods to solve this in real-time.

---

## File Structure

```
iphone-sensor-fusion/
├── demo_professional.py    # Main application (run this!)
├── sensor_fusion.py        # Simple visualization version
├── robot_arm_control.py    # PyBullet-only version
├── requirements.txt        # Python dependencies
├── Summary.md              # This file
├── PROJECT_SUMMARY.md      # Technical notes for learning
└── README.md               # Quick start guide
```

---

## Tech Stack

| Component | Technology |
|-----------|------------|
| Physics Simulation | PyBullet |
| UI Framework | DearPyGui |
| Sensor Communication | HTTP/REST (phyphox) |
| 3D Rendering | PyBullet + Custom NumPy renderer |
| Screen Recording | mss + OpenCV |
| Core Language | Python 3 |

---

## Future Possible Enhancements

- [ ] Extended Kalman Filter for improved fusion
- [ ] Magnetometer integration for absolute yaw
- [ ] Trajectory recording and playback
- [ ] Gripper control with gesture detection
- [ ] Imitation learning from demonstrations
- [ ] Physical robot integration (Arduino + servos)

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| "Cannot reach phyphox" | Check WiFi, ensure remote access is enabled, verify IP |
| Robot arm moves wrong direction | Axis calibration — start with phone flat on table |
| Laggy response | Check WiFi signal strength, close other network apps |
| Recording too fast | Fixed in latest version — uses frame rate limiting |

---

---

## Acknowledgments

- [phyphox](https://phyphox.org/) — Excellent app for accessing phone sensors
- [PyBullet](https://pybullet.org/) — Physics simulation
- [DearPyGui](https://github.com/hoffstadt/DearPyGui) — Fast Python GUI

---
