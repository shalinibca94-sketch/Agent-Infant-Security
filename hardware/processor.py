"""NeoGuard processor on the Raspberry Pi.

The band (band_raw.ino on the ESP32-CAM) sends RAW sensor data every second to infant/<cot>/raw.
This program does all the processing on the Pi and publishes the results to infant/<cot>/vitals,
which the dashboard shows:
  heart rate from the infrared pulse signal (last 8 s), temperature, movement, band on skin.

Run:  cd ~/infant && source venv/bin/activate && python processor.py
"""
import json
import time
from collections import defaultdict, deque
from getpass import getpass

import numpy as np
import paho.mqtt.client as mqtt

FS = 100
WINDOW_S = 8
BUF = defaultdict(lambda: deque(maxlen=FS * WINDOW_S))     # infrared samples per cot
LAST_SEQ = {}


def heart_rate(ir):
    """Same beat detector as sensors_test.py; returns bpm or None."""
    x = np.asarray(ir, float)
    if len(x) < FS * 4 or x.mean() < 50000:
        return None

    def smooth(v, sec):
        k = max(1, int(FS * sec))
        vp = np.pad(v, (k // 2, k - 1 - k // 2), mode='edge')
        return np.convolve(vp, np.ones(k) / k, mode='valid')
    x = -(smooth(x, 0.08) - smooth(x, 2.0))
    thr = 0.5 * np.std(x)
    peaks, last = [], -FS
    for i in range(1, len(x) - 1):
        if x[i] > thr and x[i] >= x[i - 1] and x[i] > x[i + 1] and i - last > 0.3 * FS:
            peaks.append(i); last = i
    if len(peaks) < 3:
        return None
    bpm = 60.0 * FS / np.median(np.diff(peaks))
    return round(bpm) if 40 <= bpm <= 220 else None


def on_connect(client, userdata, flags, reason_code, properties):
    print('Connected to the broker' if reason_code == 0 else f'Broker refused: {reason_code}')
    client.subscribe('infant/+/raw')


def on_message(client, userdata, msg):
    cot = msg.topic.split('/')[1]
    try:
        d = json.loads(msg.payload)
    except ValueError:
        return
    seq = d.get('seq', -1)
    if cot in LAST_SEQ and seq != LAST_SEQ[cot] + 1 and seq > 0:
        print(f'{cot}: {seq - LAST_SEQ[cot] - 1} packet(s) lost')
    LAST_SEQ[cot] = seq
    ir = d.get('ir') or []
    BUF[cot].extend(ir)
    hr = heart_rate(list(BUF[cot]))
    skin = bool(ir) and float(np.mean(ir)) > 50000
    moving = False
    if d.get('mpu'):
        m = np.asarray(d['mpu'], float)
        gmag = np.linalg.norm(m[:, :3], axis=1) / 9.81
        rot = np.abs(m[:, 3:]).max() * 57.3
        moving = bool(np.abs(gmag - 1.0).max() > 0.15 or rot > 30)
    out = {'time': time.strftime('%H:%M:%S'), 'heart_rate_bpm': hr, 'skin_on_sensor': skin,
           'temperature_c': None if d.get('temp_c') is None else round(d['temp_c'], 2),
           'moving': moving, 'source': f'band {cot} (processed on Pi)', 'sensors': d.get('have')}
    client.publish(f'infant/{cot}/vitals', json.dumps(out))
    print(f"{out['time']} {cot}: HR {hr if hr else '--'} bpm | temp {out['temperature_c']} | "
          f"{'MOVING' if moving else 'still'} | skin {skin} | samples {len(ir)} | sensors {d.get('have')}")


def main():
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.username_pw_set('shalini', getpass('Broker password: '))
    client.on_connect, client.on_message = on_connect, on_message
    client.connect('localhost', 1883)
    print('Waiting for band data on infant/+/raw ... Ctrl+C to stop')
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print('\nStopped.')


if __name__ == '__main__':
    main()
