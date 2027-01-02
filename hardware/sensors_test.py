"""Infant band - bench test on the Raspberry Pi (Step 4 of the setup guide).

Reads the three band sensors wired to the Pi and prints them every few seconds:
  MAX30102  (I2C 0x57)  heart rate from the infrared pulse signal
  MPU-6050  (I2C 0x68)  movement (acceleration and rotation)
  DS18B20   (1-Wire)    skin temperature
Optionally sends each reading to the MQTT broker on the Pi (topic infant/bench/vitals).

Run:  cd ~/infant && source venv/bin/activate && python sensors_test.py
Stop: Ctrl+C
"""
import glob
import json
import time
from getpass import getpass

import numpy as np
from smbus2 import SMBus

BUS = 1                  # MAX30102 (and MPU-6050 when it shares pins 3/5)
MPU_BUSES = (1, 3)       # MPU-6050: bus 1 (shared wiring) or bus 3 (direct wiring: pins 7 and 29)
MAX_ADDR, MPU_ADDR = 0x57, 0x68
FS = 100                 # MAX30102 samples per second
WINDOW_S = 8             # seconds of pulse signal used for one heart-rate value


# ---------------- MAX30102 (heart rate) ----------------
def max_init(bus):
    bus.write_byte_data(MAX_ADDR, 0x09, 0x40)          # reset
    time.sleep(0.1)
    for reg in (0x04, 0x05, 0x06):                      # clear FIFO pointers
        bus.write_byte_data(MAX_ADDR, reg, 0x00)
    bus.write_byte_data(MAX_ADDR, 0x08, 0x1F)          # no averaging, FIFO rollover
    bus.write_byte_data(MAX_ADDR, 0x0A, 0x27)          # 100 samples/s, 18-bit
    bus.write_byte_data(MAX_ADDR, 0x0C, 0x24)          # red LED current
    bus.write_byte_data(MAX_ADDR, 0x0D, 0x24)          # infrared LED current
    bus.write_byte_data(MAX_ADDR, 0x09, 0x03)          # SpO2 mode (red + infrared)


def max_read(bus):
    """Return the new infrared samples waiting in the sensor's buffer."""
    wr = bus.read_byte_data(MAX_ADDR, 0x04)
    rd = bus.read_byte_data(MAX_ADDR, 0x06)
    n = (wr - rd) & 0x1F
    ir = []
    for _ in range(n):
        d = bus.read_i2c_block_data(MAX_ADDR, 0x07, 6)
        ir.append(((d[3] << 16) | (d[4] << 8) | d[5]) & 0x3FFFF)
    return ir


def heart_rate(ir):
    """Simple beat detector on the infrared signal; returns bpm or None."""
    x = np.asarray(ir, float)
    if len(x) < FS * 4 or x.mean() < 50000:            # too short, or no finger/skin on sensor
        return None
    def smooth(v, sec):
        k = max(1, int(FS * sec))
        vp = np.pad(v, (k // 2, k - 1 - k // 2), mode='edge')
        return np.convolve(vp, np.ones(k) / k, mode='valid')
    x = smooth(x, 0.08) - smooth(x, 2.0)               # keep the pulse, remove noise and slow baseline
    x = -x                                             # blood pulse lowers the infrared level
    thr = 0.5 * np.std(x)
    peaks, last = [], -FS
    for i in range(1, len(x) - 1):
        if x[i] > thr and x[i] >= x[i - 1] and x[i] > x[i + 1] and i - last > 0.3 * FS:
            peaks.append(i); last = i
    if len(peaks) < 3:
        return None
    bpm = 60.0 * FS / np.median(np.diff(peaks))
    return round(bpm) if 40 <= bpm <= 220 else None


# ---------------- MPU-6050 (movement) ----------------
def mpu_init(bus):
    bus.write_byte_data(MPU_ADDR, 0x6B, 0x00)          # wake up


def mpu_read(bus):
    def word(h):
        v = (h[0] << 8) | h[1]
        return v - 65536 if v > 32767 else v
    d = bus.read_i2c_block_data(MPU_ADDR, 0x3B, 14)
    acc = [word(d[i:i + 2]) / 16384.0 for i in (0, 2, 4)]     # g
    gyr = [word(d[i:i + 2]) / 131.0 for i in (8, 10, 12)]     # degrees per second
    return acc, gyr


# ---------------- DS18B20 (temperature) ----------------
def temp_read():
    f = glob.glob('/sys/bus/w1/devices/28-*/temperature')
    if not f:
        return None
    try:
        return int(open(f[0]).read().strip()) / 1000.0
    except (OSError, ValueError):
        return None


def main():
    client = None
    if input('Send readings to the MQTT broker too? (y/n): ').strip().lower() == 'y':
        import paho.mqtt.client as mqtt
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
        client.username_pw_set('shalini', getpass('Broker password: '))
        try:
            client.connect('localhost', 1883)
            client.loop_start()
            print('Connected to the broker; topic infant/bench/vitals')
        except OSError as e:
            print(f'Could not reach the MQTT broker ({e}). Is Mosquitto running? '
                  '(sudo systemctl status mosquitto). Continuing without it.')
            client = None

    bus = SMBus(BUS)
    mbus = None
    for b in MPU_BUSES:                          # find the MPU-6050 on bus 1 or bus 3
        try:
            cand = SMBus(b); cand.read_byte_data(MPU_ADDR, 0x75); mbus = cand; break
        except (OSError, FileNotFoundError):
            pass
    have_max = have_mpu = True
    try:
        max_init(bus)
    except OSError:
        have_max = False; print('MAX30102 not found at 0x57 - check its wires')
    try:
        if mbus is None:
            raise OSError
        mpu_init(mbus)
    except OSError:
        have_mpu = False; print('MPU-6050 not found at 0x68 on bus 1 or 3 - check its wires')
    if temp_read() is None:
        print('DS18B20 not found - check its wires and the 4.7 kOhm resistor')

    print('Place a fingertip gently on the MAX30102 (red light) and keep still. Ctrl+C to stop.\n')
    ir_buf, t_last = [], time.time()
    try:
        while True:
            if have_max:
                ir_buf += max_read(bus)
                ir_buf = ir_buf[-FS * WINDOW_S:]
            time.sleep(0.05)
            if time.time() - t_last < 2:
                continue
            t_last = time.time()
            hr = heart_rate(ir_buf) if have_max else None
            acc, gyr = mpu_read(mbus) if have_mpu else ([0, 0, 0], [0, 0, 0])
            moving = have_mpu and (abs(np.linalg.norm(acc) - 1.0) > 0.15 or max(map(abs, gyr)) > 30)
            temp = temp_read()
            msg = {'time': time.strftime('%H:%M:%S'),
                   'heart_rate_bpm': hr,
                   'skin_on_sensor': bool(have_max and ir_buf and np.mean(ir_buf[-FS:]) > 50000),
                   'temperature_c': temp,
                   'moving': bool(moving),
                   'accel_g': [round(a, 2) for a in acc]}
            print(f"{msg['time']}  heart rate: {hr if hr else '--'} bpm  |  "
                  f"temperature: {temp if temp is not None else '--'} C  |  "
                  f"{'MOVING' if moving else 'still'}  |  skin on sensor: {msg['skin_on_sensor']}"
                  f"  (light level {int(np.mean(ir_buf[-FS:])) if ir_buf else 0})")
            if client:
                client.publish('infant/bench/vitals', json.dumps(msg))
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        if have_max:
            try: bus.write_byte_data(MAX_ADDR, 0x09, 0x80)   # LEDs off (shutdown)
            except OSError: pass
        bus.close()
        if client:
            client.loop_stop(); client.disconnect()


if __name__ == '__main__':
    main()
