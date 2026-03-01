"""
iPhone IMU Sensor Fusion - Real-time 3D Orientation Visualization
Reads accelerometer and gyroscope data from phyphox app and fuses them
using a complementary filter to display phone orientation.
"""

import sys
import time
import math
import requests
import numpy as np
import pygame
from pygame.locals import *
from OpenGL.GL import *
from OpenGL.GLU import *

# ============================================================================
# CONFIGURATION - Update PHONE_IP before running!
# ============================================================================
PHONE_IP = "192.168.1.194"  # <-- CHANGE THIS to your phone's IP from phyphox
PHONE_PORT = 80
FILTER_ALPHA = 0.98  # Complementary filter: 98% gyro, 2% accelerometer

# ============================================================================
# COMPLEMENTARY FILTER
# ============================================================================
class ComplementaryFilter:
    """
    Fuses accelerometer and gyroscope data for stable orientation estimation.

    Why this works:
    - Accelerometer: Measures gravity direction, gives absolute orientation
      but is noisy and affected by movement
    - Gyroscope: Measures rotation rate, smooth but drifts over time
    - Complementary filter: Trust gyro for short-term, accel for long-term
    """

    def __init__(self, alpha=0.98):
        self.alpha = alpha
        self.roll = 0.0   # Rotation around X axis
        self.pitch = 0.0  # Rotation around Y axis
        self.yaw = 0.0    # Rotation around Z axis (gyro only, no absolute reference)
        self.last_time = None

    def update(self, accel, gyro):
        """
        Update orientation estimate with new sensor readings.

        Args:
            accel: (ax, ay, az) accelerometer in m/s^2
            gyro: (gx, gy, gz) gyroscope in rad/s

        Returns:
            (roll, pitch, yaw) in degrees
        """
        current_time = time.time()

        if self.last_time is None:
            self.last_time = current_time
            return (0.0, 0.0, 0.0)

        dt = current_time - self.last_time
        self.last_time = current_time

        ax, ay, az = accel
        gx, gy, gz = gyro

        # Calculate orientation from accelerometer (gravity direction)
        # Only valid for roll and pitch - yaw has no gravity reference
        accel_roll = math.atan2(ay, az) * 180 / math.pi
        accel_pitch = math.atan2(-ax, math.sqrt(ay*ay + az*az)) * 180 / math.pi

        # Convert gyro from rad/s to deg/s
        gyro_roll_rate = gx * 180 / math.pi
        gyro_pitch_rate = gy * 180 / math.pi
        gyro_yaw_rate = gz * 180 / math.pi

        # Complementary filter fusion
        # High-pass filter on gyro (trust short-term rotation)
        # Low-pass filter on accel (trust long-term gravity direction)
        self.roll = self.alpha * (self.roll + gyro_roll_rate * dt) + (1 - self.alpha) * accel_roll
        self.pitch = self.alpha * (self.pitch + gyro_pitch_rate * dt) + (1 - self.alpha) * accel_pitch
        self.yaw = self.yaw + gyro_yaw_rate * dt  # Gyro only, will drift

        return (self.roll, self.pitch, self.yaw)


# ============================================================================
# PHYPHOX DATA READER
# ============================================================================
class PhyphoxReader:
    """Reads sensor data from phyphox app via HTTP."""

    def __init__(self, ip, port=8080):
        self.base_url = f"http://{ip}:{port}"
        self.session = requests.Session()
        self.session.timeout = 0.5

    def get_sensor_data(self):
        """
        Fetch accelerometer and gyroscope data from phyphox.

        Returns:
            (accel, gyro) tuples or (None, None) on error
        """
        try:
            # phyphox exposes sensor buffers via GET request
            url = f"{self.base_url}/get?accX&accY&accZ&gyroX&gyroY&gyroZ"
            response = self.session.get(url, timeout=0.5)
            data = response.json()

            # Extract latest values from buffers
            buffer = data.get("buffer", {})

            # Get most recent accelerometer reading
            acc_x = self._get_latest(buffer, "accX")
            acc_y = self._get_latest(buffer, "accY")
            acc_z = self._get_latest(buffer, "accZ")

            # Get most recent gyroscope reading
            gyro_x = self._get_latest(buffer, "gyroX")
            gyro_y = self._get_latest(buffer, "gyroY")
            gyro_z = self._get_latest(buffer, "gyroZ")

            if None in (acc_x, acc_y, acc_z, gyro_x, gyro_y, gyro_z):
                return None, None

            return (acc_x, acc_y, acc_z), (gyro_x, gyro_y, gyro_z)

        except Exception as e:
            return None, None

    def _get_latest(self, buffer, key):
        """Extract the most recent value from a phyphox buffer."""
        if key not in buffer:
            return None
        values = buffer[key].get("buffer", [])
        if not values:
            return None
        return values[-1]

    def test_connection(self):
        """Test if phyphox is reachable and show available buffers."""
        try:
            # Test with a specific buffer (empty /get returns 400)
            response = self.session.get(f"{self.base_url}/get?accX", timeout=2)
            if response.status_code == 200:
                data = response.json()
                print(f"\n[DEBUG] Connected! Got accX data.")
                return True
            print(f"\n[DEBUG] HTTP status: {response.status_code}")
            return False
        except Exception as e:
            print(f"\n[DEBUG] Connection error: {e}")
            return False


# ============================================================================
# 3D VISUALIZATION
# ============================================================================
class PhoneVisualizer:
    """Renders a 3D phone model that rotates with sensor data."""

    def __init__(self, width=800, height=600):
        pygame.init()
        pygame.display.set_mode((width, height), DOUBLEBUF | OPENGL)
        pygame.display.set_caption("iPhone Sensor Fusion - 3D Orientation")

        # OpenGL setup
        glEnable(GL_DEPTH_TEST)
        glEnable(GL_LIGHTING)
        glEnable(GL_LIGHT0)
        glEnable(GL_COLOR_MATERIAL)

        # Camera setup
        glMatrixMode(GL_PROJECTION)
        gluPerspective(45, width/height, 0.1, 50.0)
        glMatrixMode(GL_MODELVIEW)
        glTranslatef(0.0, 0.0, -5)

        # Lighting
        glLight(GL_LIGHT0, GL_POSITION, (5, 5, 5, 1))
        glLight(GL_LIGHT0, GL_AMBIENT, (0.2, 0.2, 0.2, 1))
        glLight(GL_LIGHT0, GL_DIFFUSE, (0.8, 0.8, 0.8, 1))

    def draw_phone(self, roll, pitch, yaw):
        """Draw a 3D phone shape rotated to match orientation."""
        glClear(GL_COLOR_BUFFER_BIT | GL_DEPTH_BUFFER_BIT)
        glLoadIdentity()
        glTranslatef(0, 0, -5)

        # Apply rotations (order matters!)
        glRotatef(yaw, 0, 0, 1)    # Z-axis rotation
        glRotatef(pitch, 1, 0, 0)  # X-axis rotation
        glRotatef(roll, 0, 1, 0)   # Y-axis rotation

        # Phone dimensions (scaled for visibility)
        w, h, d = 0.4, 0.8, 0.05  # width, height, depth

        # Draw phone body
        glBegin(GL_QUADS)

        # Front face (screen) - dark gray
        glColor3f(0.2, 0.2, 0.2)
        glNormal3f(0, 0, 1)
        glVertex3f(-w, -h, d)
        glVertex3f(w, -h, d)
        glVertex3f(w, h, d)
        glVertex3f(-w, h, d)

        # Back face - silver
        glColor3f(0.7, 0.7, 0.75)
        glNormal3f(0, 0, -1)
        glVertex3f(-w, -h, -d)
        glVertex3f(-w, h, -d)
        glVertex3f(w, h, -d)
        glVertex3f(w, -h, -d)

        # Top face
        glColor3f(0.5, 0.5, 0.55)
        glNormal3f(0, 1, 0)
        glVertex3f(-w, h, -d)
        glVertex3f(-w, h, d)
        glVertex3f(w, h, d)
        glVertex3f(w, h, -d)

        # Bottom face
        glNormal3f(0, -1, 0)
        glVertex3f(-w, -h, -d)
        glVertex3f(w, -h, -d)
        glVertex3f(w, -h, d)
        glVertex3f(-w, -h, d)

        # Right face
        glNormal3f(1, 0, 0)
        glVertex3f(w, -h, -d)
        glVertex3f(w, h, -d)
        glVertex3f(w, h, d)
        glVertex3f(w, -h, d)

        # Left face
        glNormal3f(-1, 0, 0)
        glVertex3f(-w, -h, -d)
        glVertex3f(-w, -h, d)
        glVertex3f(-w, h, d)
        glVertex3f(-w, h, -d)

        glEnd()

        # Draw coordinate axes for reference
        glDisable(GL_LIGHTING)
        glBegin(GL_LINES)
        # X axis - Red
        glColor3f(1, 0, 0)
        glVertex3f(0, 0, 0)
        glVertex3f(1.5, 0, 0)
        # Y axis - Green
        glColor3f(0, 1, 0)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 1.5, 0)
        # Z axis - Blue
        glColor3f(0, 0, 1)
        glVertex3f(0, 0, 0)
        glVertex3f(0, 0, 1.5)
        glEnd()
        glEnable(GL_LIGHTING)

    def draw_hud(self, roll, pitch, yaw, connected):
        """Draw heads-up display with angle values using window title."""
        # Use window title instead of OpenGL text (more compatible)
        status = "OK" if connected else "NO DATA"
        pygame.display.set_caption(
            f"Sensor Fusion | Roll:{roll:6.1f} Pitch:{pitch:6.1f} Yaw:{yaw:6.1f} | {status}"
        )

    def update(self, roll, pitch, yaw, connected):
        """Update the display with new orientation."""
        self.draw_phone(roll, pitch, yaw)
        self.draw_hud(roll, pitch, yaw, connected)
        pygame.display.flip()

    def check_quit(self):
        """Check for quit events."""
        for event in pygame.event.get():
            if event.type == QUIT:
                return True
            if event.type == KEYDOWN and event.key == K_ESCAPE:
                return True
        return False


# ============================================================================
# DATA LOGGER (for comparison graphs)
# ============================================================================
class DataLogger:
    """Logs sensor data for later analysis and visualization."""

    def __init__(self, max_samples=500):
        self.max_samples = max_samples
        self.timestamps = []
        self.raw_accel_roll = []
        self.raw_accel_pitch = []
        self.raw_gyro_roll = []
        self.raw_gyro_pitch = []
        self.fused_roll = []
        self.fused_pitch = []

    def log(self, accel, gyro, fused):
        """Log a data point."""
        self.timestamps.append(time.time())

        ax, ay, az = accel
        accel_roll = math.atan2(ay, az) * 180 / math.pi
        accel_pitch = math.atan2(-ax, math.sqrt(ay*ay + az*az)) * 180 / math.pi

        self.raw_accel_roll.append(accel_roll)
        self.raw_accel_pitch.append(accel_pitch)
        self.fused_roll.append(fused[0])
        self.fused_pitch.append(fused[1])

        # Trim to max samples
        if len(self.timestamps) > self.max_samples:
            self.timestamps.pop(0)
            self.raw_accel_roll.pop(0)
            self.raw_accel_pitch.pop(0)
            self.fused_roll.pop(0)
            self.fused_pitch.pop(0)

    def save_csv(self, filename="sensor_log.csv"):
        """Save logged data to CSV for analysis."""
        with open(filename, 'w') as f:
            f.write("timestamp,accel_roll,accel_pitch,fused_roll,fused_pitch\n")
            for i in range(len(self.timestamps)):
                f.write(f"{self.timestamps[i]},{self.raw_accel_roll[i]},"
                       f"{self.raw_accel_pitch[i]},{self.fused_roll[i]},"
                       f"{self.fused_pitch[i]}\n")
        print(f"Data saved to {filename}")


# ============================================================================
# MAIN APPLICATION
# ============================================================================
def main():
    print("=" * 60)
    print("iPhone IMU Sensor Fusion - 3D Orientation Visualization")
    print("=" * 60)

    # Allow IP override from command line
    phone_ip = sys.argv[1] if len(sys.argv) > 1 else PHONE_IP

    print(f"\nConnecting to phyphox at: {phone_ip}:{PHONE_PORT}")
    print("Make sure phyphox 'Remote Access' is enabled!")
    print("\nControls:")
    print("  ESC - Quit")
    print("  S   - Save data log to CSV")
    print("-" * 60)

    # Initialize components
    reader = PhyphoxReader(phone_ip, PHONE_PORT)
    sensor_filter = ComplementaryFilter(alpha=FILTER_ALPHA)
    visualizer = PhoneVisualizer()
    logger = DataLogger()

    # Test connection
    if reader.test_connection():
        print("\n[OK] Connected to phyphox!")
    else:
        print("\n[WARNING] Cannot reach phyphox. Check:")
        print("  1. Phone and PC on same WiFi network")
        print("  2. Remote Access enabled in phyphox")
        print("  3. IP address is correct")
        print("\nContinuing anyway - will retry connection...")

    print("\nStarting visualization... Move your phone!")

    # Main loop
    roll, pitch, yaw = 0, 0, 0
    connected = False
    clock = pygame.time.Clock()

    try:
        while True:
            # Check for quit
            if visualizer.check_quit():
                break

            # Check for key presses
            keys = pygame.key.get_pressed()
            if keys[K_s]:
                logger.save_csv()

            # Get sensor data
            accel, gyro = reader.get_sensor_data()

            if accel is not None and gyro is not None:
                if not connected:  # First successful read
                    print("[OK] Receiving sensor data!")
                connected = True
                # Update filter
                roll, pitch, yaw = sensor_filter.update(accel, gyro)
                # Log data
                logger.log(accel, gyro, (roll, pitch, yaw))
            else:
                if connected:  # Just lost connection
                    print("[WARNING] Lost connection...")
                connected = False

            # Update visualization
            visualizer.update(roll, pitch, yaw, connected)

            # Cap at 60 FPS
            clock.tick(60)

    except KeyboardInterrupt:
        print("\nShutting down...")

    finally:
        pygame.quit()
        print("\nSession complete!")

        # Offer to save data
        if logger.timestamps:
            logger.save_csv("sensor_fusion_log.csv")


if __name__ == "__main__":
    main()
