# iPhone IMU Sensor Fusion

Real-time 3D orientation visualization using iPhone accelerometer and gyroscope data, fused with a complementary filter.

![Demo](demo.gif)

## What This Does

Your iPhone has the same IMU (Inertial Measurement Unit) sensors used in robots, drones, and self-driving cars. This project:

1. **Streams real sensor data** from your iPhone via the phyphox app
2. **Fuses accelerometer + gyroscope** using a complementary filter
3. **Visualizes orientation** as a 3D phone that rotates in real-time

## Why Sensor Fusion?

| Sensor | Pros | Cons |
|--------|------|------|
| Accelerometer | No drift, measures gravity | Noisy, affected by movement |
| Gyroscope | Smooth, fast response | Drifts over time |
| **Fused** | **Smooth AND drift-free** | Best of both worlds |

The complementary filter combines both: trust the gyroscope for quick movements, trust the accelerometer for long-term stability.

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Set Up phyphox on iPhone
1. Open phyphox app
2. Go to **Accelerometer and Gyroscope** experiment (or create one with both sensors)
3. Tap **three dots menu → Allow Remote Access**
4. Note the IP address shown (e.g., `192.168.1.42`)

### 3. Update IP Address
Edit `sensor_fusion.py` line 18:
```python
PHONE_IP = "192.168.1.42"  # <-- Your phone's IP here
```

### 4. Run It
```bash
python sensor_fusion.py
```

Or pass IP as argument:
```bash
python sensor_fusion.py 192.168.1.42
```

## Controls

| Key | Action |
|-----|--------|
| ESC | Quit |
| S | Save sensor log to CSV |

## Files

- `sensor_fusion.py` - Main application
- `requirements.txt` - Python dependencies
- `sensor_fusion_log.csv` - Generated data log (after pressing S)

## How the Complementary Filter Works

```
angle = α × (angle + gyro × dt) + (1-α) × accel_angle
        └──────────────────────┘   └─────────────────┘
         High-pass (gyro)           Low-pass (accel)
         Trust short-term           Trust long-term
```

With α = 0.98, we trust the gyroscope 98% for quick changes, but let the accelerometer slowly correct any drift.

## Project Structure

```
sensor_fusion.py
├── ComplementaryFilter  - The sensor fusion algorithm
├── PhyphoxReader        - HTTP client for phyphox data
├── PhoneVisualizer      - PyGame/OpenGL 3D rendering
├── DataLogger           - Records data for analysis
└── main()               - Application loop
```

## Skills Demonstrated

- **Sensor Fusion** - Core robotics/perception technique
- **Real-time Data Processing** - 60Hz update loop
- **3D Graphics** - OpenGL visualization
- **State Estimation** - Orientation from noisy sensors

## Troubleshooting

**"Cannot reach phyphox"**
- Ensure phone and PC are on the same WiFi network
- Check that Remote Access is enabled in phyphox
- Verify the IP address is correct

**Visualization doesn't match phone orientation**
- Phone coordinate system may differ - try rotating 90°
- Ensure you're running an experiment with BOTH accelerometer AND gyroscope

**Laggy response**
- Check WiFi signal strength
- Close other apps using network

## Next Steps (Enhancements)

- [ ] Implement Kalman filter for comparison
- [ ] Add magnetometer for absolute yaw reference
- [ ] Create comparison graphs (raw vs fused)
- [ ] Add recording/playback functionality

---

Built for portfolio demonstration of sensor fusion fundamentals.
