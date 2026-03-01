"""
iPhone IMU → Robot Arm Control + Sensor Fusion Visualization
Uses phone orientation to control a simulated Kuka robot arm in PyBullet.
Shows both the phone orientation AND the robot arm in a single view.
This demonstrates the complete robotics loop: Sensors → Processing → Actuation
"""

import sys
import time
import math
import numpy as np
import pybullet as p
import pybullet_data
import requests

# ============================================================================
# CONFIGURATION
# ============================================================================
PHONE_IP = "192.168.1.194"
PHONE_PORT = 80
FILTER_ALPHA = 0.98

# Robot arm workspace mapping
ARM_CENTER = [0.5, 0.0, 0.5]  # Base position (x, y, z)
ARM_RANGE = 0.3  # How far the arm moves based on tilt (meters)

# Phone visualization position (to the left of robot)
PHONE_POSITION = [-0.5, 0.0, 0.5]
PHONE_SCALE = 0.15  # Size of phone model

# ============================================================================
# COMPLEMENTARY FILTER (same as main project)
# ============================================================================
class ComplementaryFilter:
    """Fuses accelerometer and gyroscope for stable orientation."""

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

        # Orientation from accelerometer
        accel_roll = math.atan2(ay, az) * 180 / math.pi
        accel_pitch = math.atan2(-ax, math.sqrt(ay*ay + az*az)) * 180 / math.pi

        # Gyro rates in deg/s
        gyro_roll_rate = gx * 180 / math.pi
        gyro_pitch_rate = gy * 180 / math.pi
        gyro_yaw_rate = gz * 180 / math.pi

        # Complementary filter
        self.roll = self.alpha * (self.roll + gyro_roll_rate * dt) + (1 - self.alpha) * accel_roll
        self.pitch = self.alpha * (self.pitch + gyro_pitch_rate * dt) + (1 - self.alpha) * accel_pitch
        self.yaw = self.yaw + gyro_yaw_rate * dt

        return (self.roll, self.pitch, self.yaw)


# ============================================================================
# PHYPHOX READER (same as main project)
# ============================================================================
class PhyphoxReader:
    """Reads sensor data from phyphox app."""

    def __init__(self, ip, port=80):
        self.base_url = f"http://{ip}:{port}"
        self.session = requests.Session()

    def get_sensor_data(self):
        try:
            url = f"{self.base_url}/get?accX&accY&accZ&gyroX&gyroY&gyroZ"
            response = self.session.get(url, timeout=0.5)
            data = response.json()
            buffer = data.get("buffer", {})

            acc_x = self._get_latest(buffer, "accX")
            acc_y = self._get_latest(buffer, "accY")
            acc_z = self._get_latest(buffer, "accZ")
            gyro_x = self._get_latest(buffer, "gyroX")
            gyro_y = self._get_latest(buffer, "gyroY")
            gyro_z = self._get_latest(buffer, "gyroZ")

            if None in (acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z):
                return None, None
            return (acc_x, acc_y, acc_z), (gyro_x, gyro_y, gyro_z)
        except:
            return None, None

    def _get_latest(self, buffer, key):
        if key not in buffer:
            return None
        values = buffer[key].get("buffer", [])
        return values[-1] if values else None

    def test_connection(self):
        try:
            response = self.session.get(f"{self.base_url}/get?accX", timeout=2)
            return response.status_code == 200
        except:
            return False


# ============================================================================
# ROBOT ARM CONTROLLER
# ============================================================================
class RobotArmController:
    """Controls a Kuka robot arm in PyBullet simulation."""

    def __init__(self):
        # Start PyBullet in GUI mode
        self.physics_client = p.connect(p.GUI)
        p.setAdditionalSearchPath(pybullet_data.getDataPath())

        # Set up the simulation
        p.setGravity(0, 0, -9.81)
        p.setRealTimeSimulation(1)

        # Load ground plane
        self.plane_id = p.loadURDF("plane.urdf")

        # Load Kuka robot arm
        self.robot_id = p.loadURDF(
            "kuka_iiwa/model.urdf",
            basePosition=[0, 0, 0],
            useFixedBase=True
        )

        # Get joint info
        self.num_joints = p.getNumJoints(self.robot_id)
        self.end_effector_index = self.num_joints - 1

        # Joint limits for IK
        self.joint_lower = []
        self.joint_upper = []
        self.joint_ranges = []
        self.rest_poses = []

        for i in range(self.num_joints):
            joint_info = p.getJointInfo(self.robot_id, i)
            self.joint_lower.append(joint_info[8])
            self.joint_upper.append(joint_info[9])
            self.joint_ranges.append(joint_info[9] - joint_info[8])
            self.rest_poses.append(0.0)

        # Set initial pose
        self.rest_poses = [0, -0.5, 0, 1.0, 0, -0.5, 0]
        for i in range(min(7, self.num_joints)):
            p.resetJointState(self.robot_id, i, self.rest_poses[i])

        # Add visual target sphere
        visual_shape = p.createVisualShape(
            p.GEOM_SPHERE,
            radius=0.05,
            rgbaColor=[1, 0, 0, 0.7]
        )
        self.target_id = p.createMultiBody(
            baseMass=0,
            baseVisualShapeIndex=visual_shape,
            basePosition=ARM_CENTER
        )

        # Camera setup for better view (adjusted to see both phone and arm)
        p.resetDebugVisualizerCamera(
            cameraDistance=2.0,
            cameraYaw=60,
            cameraPitch=-25,
            cameraTargetPosition=[0.0, 0, 0.3]
        )

        # Create phone visualization model
        self.phone_id = self._create_phone_model()

        # Add labels
        self._add_scene_labels()

        print("\n[PyBullet] Robot arm + Phone visualization loaded!")
        print("  - Phone model on the left shows sensor fusion orientation")
        print("  - Robot arm on the right follows phone tilt")

    def _create_phone_model(self):
        """Create a 3D phone model in PyBullet."""
        # Phone dimensions
        phone_width = PHONE_SCALE * 0.75
        phone_height = PHONE_SCALE * 1.5
        phone_depth = PHONE_SCALE * 0.1

        # Create phone body (dark gray)
        phone_collision = p.createCollisionShape(
            p.GEOM_BOX,
            halfExtents=[phone_width/2, phone_depth/2, phone_height/2]
        )
        phone_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[phone_width/2, phone_depth/2, phone_height/2],
            rgbaColor=[0.2, 0.2, 0.2, 1.0]
        )

        # Create screen (slightly smaller, lighter)
        screen_visual = p.createVisualShape(
            p.GEOM_BOX,
            halfExtents=[phone_width/2 * 0.9, phone_depth/2 + 0.001, phone_height/2 * 0.85],
            rgbaColor=[0.1, 0.1, 0.15, 1.0],
            visualFramePosition=[0, phone_depth/2, 0]
        )

        phone_id = p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=phone_visual,
            basePosition=PHONE_POSITION,
            baseOrientation=[0, 0, 0, 1]
        )

        # Add coordinate axes to phone
        self._add_phone_axes()

        return phone_id

    def _add_phone_axes(self):
        """Add XYZ coordinate axes near the phone."""
        axis_length = 0.15
        origin = [PHONE_POSITION[0], PHONE_POSITION[1], PHONE_POSITION[2] - 0.3]

        # X axis - Red
        p.addUserDebugLine(origin, [origin[0] + axis_length, origin[1], origin[2]], [1, 0, 0], lineWidth=3)
        p.addUserDebugText("X", [origin[0] + axis_length + 0.02, origin[1], origin[2]], [1, 0, 0], textSize=1)

        # Y axis - Green
        p.addUserDebugLine(origin, [origin[0], origin[1] + axis_length, origin[2]], [0, 1, 0], lineWidth=3)
        p.addUserDebugText("Y", [origin[0], origin[1] + axis_length + 0.02, origin[2]], [0, 1, 0], textSize=1)

        # Z axis - Blue
        p.addUserDebugLine(origin, [origin[0], origin[1], origin[2] + axis_length], [0, 0, 1], lineWidth=3)
        p.addUserDebugText("Z", [origin[0], origin[1], origin[2] + axis_length + 0.02], [0, 0, 1], textSize=1)

    def _add_scene_labels(self):
        """Add labels to the scene."""
        # Title
        p.addUserDebugText(
            "iPhone IMU Sensor Fusion → Robot Control",
            [0.0, 0.5, 1.0],
            [1, 1, 1],
            textSize=1.5
        )

        # Phone label
        p.addUserDebugText(
            "Sensor Fusion",
            [PHONE_POSITION[0], PHONE_POSITION[1], PHONE_POSITION[2] + 0.25],
            [0.8, 0.8, 1.0],
            textSize=1.2
        )

        # Robot label
        p.addUserDebugText(
            "Robot Arm (IK Control)",
            [0.5, 0.0, 0.9],
            [1.0, 0.8, 0.8],
            textSize=1.2
        )

    def update_phone_orientation(self, roll, pitch, yaw):
        """Update the phone model's orientation based on sensor fusion output."""
        # Convert degrees to radians
        roll_rad = math.radians(roll)
        pitch_rad = math.radians(pitch)
        yaw_rad = math.radians(yaw)

        # Create quaternion from euler angles
        quaternion = p.getQuaternionFromEuler([pitch_rad, roll_rad, yaw_rad])

        # Update phone position and orientation
        p.resetBasePositionAndOrientation(
            self.phone_id,
            PHONE_POSITION,
            quaternion
        )

        # Update on-screen angle display
        self._update_angle_display(roll, pitch, yaw)

    def _update_angle_display(self, roll, pitch, yaw):
        """Update the on-screen angle text."""
        # Remove old text if exists
        if hasattr(self, 'angle_text_id'):
            p.removeUserDebugItem(self.angle_text_id)

        # Add new text
        text = f"Roll: {roll:6.1f}°  Pitch: {pitch:6.1f}°  Yaw: {yaw:6.1f}°"
        self.angle_text_id = p.addUserDebugText(
            text,
            [PHONE_POSITION[0] - 0.2, PHONE_POSITION[1], PHONE_POSITION[2] - 0.15],
            [1, 1, 0],
            textSize=1.0
        )

    def orientation_to_position(self, roll, pitch, yaw):
        """
        Convert phone orientation to target end effector position.
        Roll  → Y movement (left/right)
        Pitch → Z movement (up/down)
        Yaw   → X movement (forward/back)
        """
        # Clamp angles to reasonable range
        roll = np.clip(roll, -45, 45)
        pitch = np.clip(pitch, -45, 45)
        yaw = np.clip(yaw, -90, 90)

        # Map angles to position offsets
        x = ARM_CENTER[0] + (yaw / 90.0) * ARM_RANGE
        y = ARM_CENTER[1] + (roll / 45.0) * ARM_RANGE
        z = ARM_CENTER[2] + (pitch / 45.0) * ARM_RANGE

        # Clamp to workspace
        z = max(0.1, z)  # Don't go below ground

        return [x, y, z]

    def move_to_target(self, target_pos):
        """Use inverse kinematics to move arm to target position."""
        # Update visual target
        p.resetBasePositionAndOrientation(
            self.target_id,
            target_pos,
            [0, 0, 0, 1]
        )

        # Calculate inverse kinematics
        target_orientation = p.getQuaternionFromEuler([0, math.pi, 0])

        joint_poses = p.calculateInverseKinematics(
            self.robot_id,
            self.end_effector_index,
            target_pos,
            target_orientation,
            lowerLimits=self.joint_lower,
            upperLimits=self.joint_upper,
            jointRanges=self.joint_ranges,
            restPoses=self.rest_poses,
            maxNumIterations=50
        )

        # Apply joint positions
        for i in range(min(7, len(joint_poses))):
            p.setJointMotorControl2(
                self.robot_id,
                i,
                p.POSITION_CONTROL,
                targetPosition=joint_poses[i],
                force=500,
                maxVelocity=2.0
            )

    def get_end_effector_pos(self):
        """Get current end effector position."""
        state = p.getLinkState(self.robot_id, self.end_effector_index)
        return state[0]  # Position

    def step(self):
        """Step the simulation (for non-realtime mode)."""
        p.stepSimulation()

    def disconnect(self):
        """Clean up."""
        p.disconnect()


# ============================================================================
# MAIN
# ============================================================================
def main():
    print("=" * 60)
    print("iPhone IMU → Robot Arm Control")
    print("=" * 60)

    phone_ip = sys.argv[1] if len(sys.argv) > 1 else PHONE_IP

    print(f"\nConnecting to phyphox at: {phone_ip}:{PHONE_PORT}")

    # Initialize components
    reader = PhyphoxReader(phone_ip, PHONE_PORT)
    sensor_filter = ComplementaryFilter(alpha=FILTER_ALPHA)
    robot = RobotArmController()

    # Test connection
    if reader.test_connection():
        print("\n[OK] Connected to phyphox!")
    else:
        print("\n[WARNING] Cannot reach phyphox - check connection")

    print("\n" + "=" * 60)
    print("UNIFIED VIEW: Sensor Fusion + Robot Control")
    print("=" * 60)
    print("  LEFT:  Phone model shows real-time sensor fusion")
    print("  RIGHT: Robot arm follows via inverse kinematics")
    print("")
    print("  Tilt phone → Phone model rotates → Arm follows")
    print("  Press Q to quit")
    print("=" * 60)

    roll, pitch, yaw = 0, 0, 0
    connected = False
    last_print = time.time()

    try:
        while True:
            # Check for PyBullet window close
            keys = p.getKeyboardEvents()
            if ord('q') in keys or ord('Q') in keys:
                break

            # Get sensor data
            accel, gyro = reader.get_sensor_data()

            if accel is not None and gyro is not None:
                if not connected:
                    print("\n[OK] Receiving sensor data!")
                connected = True

                # Update filter
                roll, pitch, yaw = sensor_filter.update(accel, gyro)

                # Update phone visualization (shows sensor fusion output)
                robot.update_phone_orientation(roll, pitch, yaw)

                # Convert to target position
                target_pos = robot.orientation_to_position(roll, pitch, yaw)

                # Move robot arm
                robot.move_to_target(target_pos)

                # Print status periodically
                if time.time() - last_print > 0.5:
                    ee_pos = robot.get_end_effector_pos()
                    print(f"\rRoll:{roll:6.1f}° Pitch:{pitch:6.1f}° Yaw:{yaw:6.1f}° | "
                          f"Target:[{target_pos[0]:.2f}, {target_pos[1]:.2f}, {target_pos[2]:.2f}]",
                          end="", flush=True)
                    last_print = time.time()
            else:
                if connected:
                    print("\n[WARNING] Lost connection...")
                connected = False

            # Small delay to prevent overwhelming the connection
            time.sleep(0.02)

    except KeyboardInterrupt:
        print("\n\nShutting down...")

    finally:
        robot.disconnect()
        print("Session complete!")


if __name__ == "__main__":
    main()
