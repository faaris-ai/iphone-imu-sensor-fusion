"""
iPhone IMU Sensor Fusion → Robot Control
Professional Demo Application

Clean, industrial-themed dashboard showing:
- Real-time sensor fusion visualization
- Robot arm inverse kinematics control
- Live telemetry data
"""

import sys
import time
import math
import os
import subprocess
import numpy as np
import threading
import requests
import pybullet as p
import pybullet_data
import dearpygui.dearpygui as dpg
import mss
import cv2
from datetime import datetime

# ============================================================================
# CONFIGURATION
# ============================================================================
PHONE_IP = "192.168.1.194"
PHONE_PORT = 80
FILTER_ALPHA = 0.98

# Window settings
WINDOW_WIDTH = 1400
WINDOW_HEIGHT = 800
RENDER_WIDTH = 560
RENDER_HEIGHT = 420

# Robot settings
ARM_CENTER = [0.5, 0.0, 0.4]
ARM_RANGE = 0.25

# Colors (industrial dark theme)
BG_COLOR = (15, 15, 20)
PANEL_COLOR = (25, 28, 35)
ACCENT_COLOR = (0, 180, 216)
TEXT_COLOR = (200, 205, 215)
SUCCESS_COLOR = (0, 200, 120)
WARNING_COLOR = (255, 180, 0)


# ============================================================================
# COMPLEMENTARY FILTER
# ============================================================================
class ComplementaryFilter:
    def __init__(self, alpha=0.98):
        self.alpha = alpha
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.last_time = None

    def update(self, accel, gyro):
        current_time = time.time()
        if self.last_time is None:
            self.last_time = current_time
            return (0.0, 0.0, 0.0)

        dt = current_time - self.last_time
        self.last_time = current_time

        ax, ay, az = accel
        gx, gy, gz = gyro

        # Calculate orientation from accelerometer
        # Phone coordinate system:
        # - Lifting top of phone (pitch) = rotation seen in ay/az
        # - Tilting phone left/right (roll) = rotation seen in ax/az
        accel_pitch = math.atan2(ay, az) * 180 / math.pi   # Lifting top up/down
        accel_roll = math.atan2(-ax, math.sqrt(ay*ay + az*az)) * 180 / math.pi  # Tilting left/right

        gyro_pitch_rate = gx * 180 / math.pi  # Rotation around phone's X axis
        gyro_roll_rate = gy * 180 / math.pi   # Rotation around phone's Y axis
        gyro_yaw_rate = gz * 180 / math.pi    # Rotation around phone's Z axis

        self.pitch = self.alpha * (self.pitch + gyro_pitch_rate * dt) + (1 - self.alpha) * accel_pitch
        self.roll = self.alpha * (self.roll + gyro_roll_rate * dt) + (1 - self.alpha) * accel_roll
        self.yaw = self.yaw + gyro_yaw_rate * dt

        return (self.roll, self.pitch, self.yaw)

    def reset(self):
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.last_time = None


# ============================================================================
# PHYPHOX READER
# ============================================================================
class PhyphoxReader:
    def __init__(self, ip, port=80):
        self.base_url = f"http://{ip}:{port}"
        self.session = requests.Session()
        self.connected = False

    def get_sensor_data(self):
        try:
            url = f"{self.base_url}/get?accX&accY&accZ&gyroX&gyroY&gyroZ"
            response = self.session.get(url, timeout=0.1)
            data = response.json()
            buffer = data.get("buffer", {})

            acc = (self._get(buffer, "accX"), self._get(buffer, "accY"), self._get(buffer, "accZ"))
            gyro = (self._get(buffer, "gyroX"), self._get(buffer, "gyroY"), self._get(buffer, "gyroZ"))

            if None in acc or None in gyro:
                self.connected = False
                return None, None

            self.connected = True
            return acc, gyro
        except:
            self.connected = False
            return None, None

    def _get(self, buffer, key):
        if key not in buffer:
            return None
        values = buffer[key].get("buffer", [])
        return values[-1] if values else None


# ============================================================================
# ROBOT ARM (PyBullet - Offscreen)
# ============================================================================
class RobotArm:
    def __init__(self):
        # Connect in DIRECT mode (no GUI window)
        self.client = p.connect(p.DIRECT)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.setGravity(0, 0, -9.81)

        # Load scene
        self.plane = p.loadURDF("plane.urdf")
        self.robot = p.loadURDF("kuka_iiwa/model.urdf", [0, 0, 0], useFixedBase=True)

        self.num_joints = p.getNumJoints(self.robot)
        self.end_effector = self.num_joints - 1

        # Joint limits
        self.lower, self.upper, self.ranges, self.rest = [], [], [], []
        for i in range(self.num_joints):
            info = p.getJointInfo(self.robot, i)
            self.lower.append(info[8])
            self.upper.append(info[9])
            self.ranges.append(info[9] - info[8])
            self.rest.append(0)

        self.rest = [0, -0.5, 0, 1.0, 0, -0.5, 0]
        for i in range(min(7, self.num_joints)):
            p.resetJointState(self.robot, i, self.rest[i])

        # Target visualization (red sphere)
        vs = p.createVisualShape(p.GEOM_SPHERE, radius=0.04, rgbaColor=[1, 0.2, 0.2, 0.9])
        self.target_vis = p.createMultiBody(0, -1, vs, ARM_CENTER)

        # Set up rendering view
        self.view_matrix = p.computeViewMatrixFromYawPitchRoll(
            cameraTargetPosition=[0.3, 0, 0.3],
            distance=1.4,
            yaw=45,
            pitch=-25,
            roll=0,
            upAxisIndex=2
        )
        self.proj_matrix = p.computeProjectionMatrixFOV(
            fov=50,
            aspect=RENDER_WIDTH / RENDER_HEIGHT,
            nearVal=0.1,
            farVal=10
        )

        self.target_pos = ARM_CENTER.copy()

    def set_target(self, roll, pitch, yaw):
        """Convert orientation to target position."""
        # Mapping:
        # - Pitch (lifting top of phone) → arm moves up/down (Z)
        # - Roll (tilting left/right) → arm moves left/right (Y)
        # - Yaw (rotating flat) → arm moves forward/back (X)
        pitch_clamped = np.clip(pitch, -60, 60)
        roll_clamped = np.clip(roll, -60, 60)
        yaw_clamped = np.clip(yaw, -90, 90)

        self.target_pos = [
            ARM_CENTER[0] - (yaw_clamped / 90.0) * ARM_RANGE,       # Yaw → X
            ARM_CENTER[1] + (roll_clamped / 60.0) * ARM_RANGE,      # Roll → Y
            max(0.15, ARM_CENTER[2] - (pitch_clamped / 60.0) * ARM_RANGE)  # Pitch → Z (up/down)
        ]

        p.resetBasePositionAndOrientation(self.target_vis, self.target_pos, [0, 0, 0, 1])

        # Inverse kinematics
        orientation = p.getQuaternionFromEuler([0, math.pi, 0])
        joints = p.calculateInverseKinematics(
            self.robot, self.end_effector, self.target_pos, orientation,
            lowerLimits=self.lower, upperLimits=self.upper,
            jointRanges=self.ranges, restPoses=self.rest
        )

        for i in range(min(7, len(joints))):
            p.setJointMotorControl2(self.robot, i, p.POSITION_CONTROL,
                                    targetPosition=joints[i], force=1000, maxVelocity=10)

    def step(self):
        # Step multiple times for faster response
        for _ in range(8):
            p.stepSimulation()

    def render(self):
        """Render the scene and return RGBA image."""
        _, _, rgba, _, _ = p.getCameraImage(
            RENDER_WIDTH, RENDER_HEIGHT,
            self.view_matrix, self.proj_matrix,
            renderer=p.ER_BULLET_HARDWARE_OPENGL
        )
        return np.array(rgba, dtype=np.uint8).reshape(RENDER_HEIGHT, RENDER_WIDTH, 4)

    def get_end_effector_pos(self):
        state = p.getLinkState(self.robot, self.end_effector)
        return state[0]


# ============================================================================
# PHONE 3D RENDERER (Software - for visualization panel)
# ============================================================================
class PhoneRenderer:
    def __init__(self, width, height):
        self.width = width
        self.height = height
        self.roll = 0
        self.pitch = 0
        self.yaw = 0

    def set_orientation(self, roll, pitch, yaw):
        self.roll = roll
        self.pitch = pitch
        self.yaw = yaw

    def render(self):
        """Render phone as a simple 3D visualization using numpy."""
        img = np.zeros((self.height, self.width, 4), dtype=np.uint8)

        # Dark background
        img[:, :] = [20, 22, 30, 255]

        # Draw grid
        grid_color = [40, 45, 55, 255]
        for i in range(0, self.width, 30):
            img[:, i:i+1] = grid_color
        for i in range(0, self.height, 30):
            img[i:i+1, :] = grid_color

        # Phone corners in 3D (centered at origin)
        w, h, d = 60, 100, 8
        corners = np.array([
            [-w, -h, -d], [w, -h, -d], [w, h, -d], [-w, h, -d],  # Back
            [-w, -h, d], [w, -h, d], [w, h, d], [-w, h, d]       # Front
        ], dtype=float)

        # Rotation matrices (inverted to match phone direction)
        pitch_rad = math.radians(-self.pitch)  # Lifting top of phone up/down
        roll_rad = math.radians(-self.roll)    # Tilting phone left/right
        yaw_rad = math.radians(self.yaw)       # Rotating phone flat on table (clockwise = clockwise)

        # Rotate around X (pitch - lifting top up/down)
        Rx = np.array([
            [1, 0, 0],
            [0, math.cos(pitch_rad), -math.sin(pitch_rad)],
            [0, math.sin(pitch_rad), math.cos(pitch_rad)]
        ])
        # Rotate around Y (roll - tilting left/right)
        Ry = np.array([
            [math.cos(roll_rad), 0, math.sin(roll_rad)],
            [0, 1, 0],
            [-math.sin(roll_rad), 0, math.cos(roll_rad)]
        ])
        # Rotate around Z (yaw - rotating flat on table)
        Rz = np.array([
            [math.cos(yaw_rad), -math.sin(yaw_rad), 0],
            [math.sin(yaw_rad), math.cos(yaw_rad), 0],
            [0, 0, 1]
        ])

        R = Rz @ Ry @ Rx
        rotated = (R @ corners.T).T

        # Simple projection
        scale = 1.5
        cx, cy = self.width // 2, self.height // 2
        projected = []
        for pt in rotated:
            x = int(cx + pt[0] * scale)
            y = int(cy - pt[1] * scale)
            projected.append((x, y))

        # Draw faces (back to front based on Z)
        faces = [
            ([0, 1, 2, 3], [50, 55, 65]),      # Back
            ([0, 1, 5, 4], [45, 50, 60]),      # Bottom
            ([2, 3, 7, 6], [45, 50, 60]),      # Top
            ([0, 3, 7, 4], [40, 45, 55]),      # Left
            ([1, 2, 6, 5], [40, 45, 55]),      # Right
            ([4, 5, 6, 7], [30, 35, 45]),      # Front (screen)
        ]

        # Sort faces by average Z (painter's algorithm)
        face_z = []
        for indices, color in faces:
            avg_z = sum(rotated[i][2] for i in indices) / 4
            face_z.append((avg_z, indices, color))
        face_z.sort(key=lambda x: x[0])

        for _, indices, color in face_z:
            pts = [projected[i] for i in indices]
            self._fill_polygon(img, pts, color + [255])

        # Draw edges
        edges = [
            (0, 1), (1, 2), (2, 3), (3, 0),  # Back
            (4, 5), (5, 6), (6, 7), (7, 4),  # Front
            (0, 4), (1, 5), (2, 6), (3, 7)   # Connecting
        ]
        for i, j in edges:
            self._draw_line(img, projected[i], projected[j], [100, 200, 255, 255])

        # Draw coordinate axes
        axis_len = 80
        origin = np.array([0, 0, 0])
        axes = [
            (np.array([axis_len, 0, 0]), [255, 80, 80, 255], "X"),
            (np.array([0, axis_len, 0]), [80, 255, 80, 255], "Y"),
            (np.array([0, 0, axis_len]), [80, 150, 255, 255], "Z"),
        ]

        origin_proj = (cx, cy)
        for axis, color, label in axes:
            rotated_axis = R @ axis
            ax = int(cx + rotated_axis[0] * scale)
            ay = int(cy - rotated_axis[1] * scale)
            self._draw_line(img, origin_proj, (ax, ay), color, thickness=2)

        return img

    def _draw_line(self, img, p1, p2, color, thickness=1):
        """Bresenham's line algorithm."""
        x1, y1 = p1
        x2, y2 = p2
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        sx = 1 if x1 < x2 else -1
        sy = 1 if y1 < y2 else -1
        err = dx - dy

        while True:
            for tx in range(-thickness//2, thickness//2 + 1):
                for ty in range(-thickness//2, thickness//2 + 1):
                    px, py = x1 + tx, y1 + ty
                    if 0 <= px < self.width and 0 <= py < self.height:
                        img[py, px] = color

            if x1 == x2 and y1 == y2:
                break
            e2 = 2 * err
            if e2 > -dy:
                err -= dy
                x1 += sx
            if e2 < dx:
                err += dx
                y1 += sy

    def _fill_polygon(self, img, pts, color):
        """Simple scanline polygon fill."""
        if len(pts) < 3:
            return

        min_y = max(0, min(p[1] for p in pts))
        max_y = min(self.height - 1, max(p[1] for p in pts))

        for y in range(min_y, max_y + 1):
            intersections = []
            n = len(pts)
            for i in range(n):
                p1, p2 = pts[i], pts[(i + 1) % n]
                if p1[1] == p2[1]:
                    continue
                if p1[1] > p2[1]:
                    p1, p2 = p2, p1
                if p1[1] <= y < p2[1]:
                    x = p1[0] + (y - p1[1]) * (p2[0] - p1[0]) / (p2[1] - p1[1])
                    intersections.append(int(x))

            intersections.sort()
            for i in range(0, len(intersections) - 1, 2):
                x1 = max(0, intersections[i])
                x2 = min(self.width - 1, intersections[i + 1])
                img[y, x1:x2+1] = color


# ============================================================================
# SCREEN RECORDER
# ============================================================================
class ScreenRecorder:
    def __init__(self):
        self.recording = False
        self.writer = None
        self.sct = mss.mss()
        self.filename = None
        self.frame_count = 0
        self.start_time = None
        self.monitor = None
        self.target_fps = 30.0
        self.frame_interval = 1.0 / self.target_fps
        self.last_frame_time = 0

    def start(self, x, y, width, height):
        """Start recording the specified region."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.filename = f"recording_{timestamp}.mp4"

        # Define capture region
        self.monitor = {"top": y, "left": x, "width": width, "height": height}

        # Initialize video writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(self.filename, fourcc, self.target_fps, (width, height))

        self.recording = True
        self.frame_count = 0
        self.start_time = time.time()
        self.last_frame_time = time.time()
        print(f"\n[RECORDING] Started: {self.filename}")

    def capture_frame(self):
        """Capture a single frame at target fps."""
        if not self.recording or self.writer is None:
            return

        # Only capture at target fps (30fps = every ~33ms)
        current_time = time.time()
        if current_time - self.last_frame_time < self.frame_interval:
            return
        self.last_frame_time = current_time

        # Capture screen
        img = self.sct.grab(self.monitor)
        frame = np.array(img)

        # Convert BGRA to BGR
        frame = cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

        # Write frame
        self.writer.write(frame)
        self.frame_count += 1

    def stop(self):
        """Stop recording and save file."""
        if not self.recording:
            return None

        self.recording = False
        if self.writer:
            self.writer.release()

        duration = time.time() - self.start_time
        print(f"\n[RECORDING] Saved: {self.filename}")
        print(f"            Duration: {duration:.1f}s, Frames: {self.frame_count}")

        saved_file = self.filename
        self.writer = None
        self.filename = None
        return saved_file


# ============================================================================
# APPLICATION STATE
# ============================================================================
class AppState:
    def __init__(self):
        self.roll = 0.0
        self.pitch = 0.0
        self.yaw = 0.0
        self.connected = False
        self.running = True
        self.fps = 0
        self.target_pos = [0, 0, 0]
        self.ee_pos = [0, 0, 0]
        self.accel = [0, 0, 0]
        self.gyro = [0, 0, 0]
        self.recording = False


# ============================================================================
# SENSOR THREAD
# ============================================================================
def sensor_loop(state, reader, sensor_filter):
    """Background thread for sensor reading."""
    while state.running:
        accel, gyro = reader.get_sensor_data()
        if accel and gyro:
            state.accel = accel
            state.gyro = gyro
            state.roll, state.pitch, state.yaw = sensor_filter.update(accel, gyro)
            state.connected = True
        else:
            state.connected = False
        time.sleep(0.008)  # ~120Hz for faster response


# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main():
    print("=" * 60)
    print("iPhone IMU Sensor Fusion - Professional Demo")
    print("=" * 60)

    phone_ip = sys.argv[1] if len(sys.argv) > 1 else PHONE_IP

    # Initialize components
    reader = PhyphoxReader(phone_ip, PHONE_PORT)
    sensor_filter = ComplementaryFilter(FILTER_ALPHA)
    robot = RobotArm()
    phone_renderer = PhoneRenderer(RENDER_WIDTH, RENDER_HEIGHT)
    state = AppState()
    recorder = ScreenRecorder()

    # Recording callback
    def toggle_recording():
        if not state.recording:
            # Get window position and size
            x = dpg.get_viewport_pos()[0]
            y = dpg.get_viewport_pos()[1]
            # Start recording
            recorder.start(x, y, WINDOW_WIDTH, WINDOW_HEIGHT)
            state.recording = True
            dpg.configure_item("record_btn", label="⏹ STOP RECORDING")
            dpg.set_value("record_indicator", "● REC")
        else:
            # Stop recording
            saved_file = recorder.stop()
            state.recording = False
            dpg.configure_item("record_btn", label="⏺ START RECORDING")
            dpg.set_value("record_indicator", "")

    # Open output folder callback
    def open_output_folder():
        folder = os.path.dirname(os.path.abspath(__file__))
        if sys.platform == "win32":
            os.startfile(folder)
        elif sys.platform == "darwin":
            subprocess.run(["open", folder])
        else:
            subprocess.run(["xdg-open", folder])

    # Start sensor thread
    sensor_thread = threading.Thread(target=sensor_loop, args=(state, reader, sensor_filter))
    sensor_thread.daemon = True
    sensor_thread.start()

    # ========== DearPyGui Setup ==========
    dpg.create_context()

    # Register textures
    with dpg.texture_registry():
        # Robot arm texture
        robot_data = np.zeros((RENDER_HEIGHT, RENDER_WIDTH, 4), dtype=np.float32).flatten() / 255.0
        dpg.add_raw_texture(RENDER_WIDTH, RENDER_HEIGHT, robot_data, format=dpg.mvFormat_Float_rgba, tag="robot_texture")

        # Phone texture
        phone_data = np.zeros((RENDER_HEIGHT, RENDER_WIDTH, 4), dtype=np.float32).flatten() / 255.0
        dpg.add_raw_texture(RENDER_WIDTH, RENDER_HEIGHT, phone_data, format=dpg.mvFormat_Float_rgba, tag="phone_texture")

    # Theme setup
    with dpg.theme() as global_theme:
        with dpg.theme_component(dpg.mvAll):
            dpg.add_theme_color(dpg.mvThemeCol_WindowBg, (15, 15, 20))
            dpg.add_theme_color(dpg.mvThemeCol_ChildBg, (25, 28, 35))
            dpg.add_theme_color(dpg.mvThemeCol_Border, (50, 55, 70))
            dpg.add_theme_color(dpg.mvThemeCol_FrameBg, (35, 38, 48))
            dpg.add_theme_color(dpg.mvThemeCol_TitleBg, (20, 22, 30))
            dpg.add_theme_color(dpg.mvThemeCol_TitleBgActive, (30, 35, 50))
            dpg.add_theme_color(dpg.mvThemeCol_Text, (200, 205, 215))
            dpg.add_theme_style(dpg.mvStyleVar_WindowRounding, 8)
            dpg.add_theme_style(dpg.mvStyleVar_ChildRounding, 6)
            dpg.add_theme_style(dpg.mvStyleVar_FrameRounding, 4)
            dpg.add_theme_style(dpg.mvStyleVar_WindowPadding, 12, 12)

    dpg.bind_theme(global_theme)

    # Record button theme
    with dpg.theme() as record_theme:
        with dpg.theme_component(dpg.mvButton):
            dpg.add_theme_color(dpg.mvThemeCol_Button, (180, 40, 40))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonHovered, (220, 60, 60))
            dpg.add_theme_color(dpg.mvThemeCol_ButtonActive, (150, 30, 30))

    # Main window
    with dpg.window(tag="main", label="Main", no_title_bar=True, no_resize=True, no_move=True):

        # Header
        dpg.add_text("iPhone IMU Sensor Fusion", color=(0, 180, 216))
        dpg.add_text("Real-time Robot Arm Control Demo", color=(120, 130, 150))
        dpg.add_separator()
        dpg.add_spacer(height=10)

        # Main content - two panels side by side
        with dpg.group(horizontal=True):

            # LEFT PANEL - Sensor Fusion Visualization
            with dpg.child_window(width=590, height=580, border=True):
                dpg.add_text("SENSOR FUSION", color=(0, 180, 216))
                dpg.add_text("Complementary Filter Output", color=(100, 110, 130))
                dpg.add_separator()
                dpg.add_spacer(height=5)

                # Phone 3D view
                dpg.add_image("phone_texture")

                dpg.add_spacer(height=10)

                # Orientation data
                with dpg.group(horizontal=True):
                    with dpg.child_window(width=180, height=80, border=True):
                        dpg.add_text("ROLL", color=(255, 100, 100))
                        dpg.add_text("0.0°", tag="roll_value", color=(255, 255, 255))
                    with dpg.child_window(width=180, height=80, border=True):
                        dpg.add_text("PITCH", color=(100, 255, 100))
                        dpg.add_text("0.0°", tag="pitch_value", color=(255, 255, 255))
                    with dpg.child_window(width=180, height=80, border=True):
                        dpg.add_text("YAW", color=(100, 150, 255))
                        dpg.add_text("0.0°", tag="yaw_value", color=(255, 255, 255))

            dpg.add_spacer(width=15)

            # RIGHT PANEL - Robot Arm Control
            with dpg.child_window(width=590, height=580, border=True):
                dpg.add_text("ROBOT ARM CONTROL", color=(0, 180, 216))
                dpg.add_text("Inverse Kinematics (Kuka IIWA)", color=(100, 110, 130))
                dpg.add_separator()
                dpg.add_spacer(height=5)

                # Robot view
                dpg.add_image("robot_texture")

                dpg.add_spacer(height=10)

                # Robot data
                with dpg.group(horizontal=True):
                    with dpg.child_window(width=280, height=80, border=True):
                        dpg.add_text("TARGET POSITION", color=(255, 100, 100))
                        dpg.add_text("X: 0.00  Y: 0.00  Z: 0.00", tag="target_pos", color=(200, 200, 200))
                    with dpg.child_window(width=280, height=80, border=True):
                        dpg.add_text("END EFFECTOR", color=(100, 200, 255))
                        dpg.add_text("X: 0.00  Y: 0.00  Z: 0.00", tag="ee_pos", color=(200, 200, 200))

        dpg.add_spacer(height=10)

        # Status bar
        with dpg.child_window(height=50, border=True):
            with dpg.group(horizontal=True):
                dpg.add_text("STATUS:", color=(150, 150, 150))
                dpg.add_text("DISCONNECTED", tag="status", color=(255, 100, 100))
                dpg.add_spacer(width=30)
                dpg.add_text("FPS:", color=(150, 150, 150))
                dpg.add_text("0", tag="fps_value", color=(200, 200, 200))
                dpg.add_spacer(width=30)
                # Mask IP for privacy (show first octet only)
                ip_parts = phone_ip.split(".")
                masked_ip = f"{ip_parts[0]}.***.***.***" if len(ip_parts) == 4 else "***.***.***"
                dpg.add_text(f"Phone IP: {masked_ip}:{PHONE_PORT}", color=(100, 100, 120))
                dpg.add_spacer(width=50)
                dpg.add_button(label="⏺ START RECORDING", tag="record_btn", callback=toggle_recording, width=180, height=30)
                dpg.bind_item_theme("record_btn", record_theme)
                dpg.add_text("", tag="record_indicator", color=(255, 50, 50))
                dpg.add_spacer(width=20)
                dpg.add_button(label="📁 Open Folder", callback=open_output_folder, width=120, height=30)

    # Viewport setup
    dpg.create_viewport(title="iPhone IMU Sensor Fusion - Robot Control Demo",
                        width=WINDOW_WIDTH, height=WINDOW_HEIGHT,
                        resizable=False)
    dpg.setup_dearpygui()
    dpg.show_viewport()
    dpg.set_primary_window("main", True)

    # Main render loop
    frame_count = 0
    last_fps_time = time.time()
    fps = 0

    print("\n[OK] Application started!")
    print("     Move your phone to control the robot arm.")
    print("     Close window to exit.\n")

    while dpg.is_dearpygui_running():
        # Update robot
        robot.set_target(state.roll, state.pitch, state.yaw)
        robot.step()

        # Update phone renderer
        phone_renderer.set_orientation(state.roll, state.pitch, state.yaw)

        # Render both views
        robot_img = robot.render()
        phone_img = phone_renderer.render()

        # Convert to float32 for DearPyGui
        robot_data = robot_img.astype(np.float32).flatten() / 255.0
        phone_data = phone_img.astype(np.float32).flatten() / 255.0

        # Update textures
        dpg.set_value("robot_texture", robot_data)
        dpg.set_value("phone_texture", phone_data)

        # Update UI text
        dpg.set_value("roll_value", f"{state.roll:+7.2f}°")
        dpg.set_value("pitch_value", f"{state.pitch:+7.2f}°")
        dpg.set_value("yaw_value", f"{state.yaw:+7.2f}°")

        state.target_pos = robot.target_pos
        state.ee_pos = robot.get_end_effector_pos()
        dpg.set_value("target_pos", f"X:{state.target_pos[0]:5.2f}  Y:{state.target_pos[1]:5.2f}  Z:{state.target_pos[2]:5.2f}")
        dpg.set_value("ee_pos", f"X:{state.ee_pos[0]:5.2f}  Y:{state.ee_pos[1]:5.2f}  Z:{state.ee_pos[2]:5.2f}")

        # Connection status
        if state.connected:
            dpg.set_value("status", "CONNECTED")
            dpg.configure_item("status", color=(0, 220, 120))
        else:
            dpg.set_value("status", "DISCONNECTED")
            dpg.configure_item("status", color=(255, 100, 100))

        # FPS counter
        frame_count += 1
        if time.time() - last_fps_time >= 1.0:
            fps = frame_count
            frame_count = 0
            last_fps_time = time.time()
        dpg.set_value("fps_value", str(fps))

        # Blink recording indicator
        if state.recording:
            if int(time.time() * 2) % 2 == 0:
                dpg.configure_item("record_indicator", color=(255, 50, 50))
            else:
                dpg.configure_item("record_indicator", color=(100, 20, 20))

        dpg.render_dearpygui_frame()

        # Capture frame if recording (after render)
        if state.recording:
            recorder.capture_frame()

    # Cleanup
    state.running = False
    if state.recording:
        recorder.stop()
    sensor_thread.join(timeout=1)
    dpg.destroy_context()
    p.disconnect()
    print("\nSession complete!")


if __name__ == "__main__":
    main()
