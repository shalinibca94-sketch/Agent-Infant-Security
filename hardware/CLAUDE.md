# Infant security kit (NeoGuard) — project context for Claude

Owner: Shalini N, PhD scholar, Alliance University, Bengaluru. PhD objectives: (1) wearable infant band
(vital signs + cry detection), (2) camera + edge AI for authorised vs unauthorised people, (3) Wi-Fi zone
tracking of the infant. Papers 4–8 (this repository) are the simulations; this folder is the hardware build.

## How to work with Shalini
- Guide step by step; she types and runs the commands and programs herself, then pastes the output.
- Give complete, ready-to-run code and exact commands; explain simply.
- Safety: test only on adults, volunteers and a doll; never on a real infant. Photos of people are
  personal data (keep on the Pi, auto-delete, access-controlled).

## Names used everywhere
- Raspberry Pi 4: hostname `shalini`, user `shalini` → `ssh shalini@shalini.local`
- Project folder on the Pi: `~/infant` (Python venv: `~/infant/venv`; run `cd ~/infant && source venv/bin/activate`)
- This repository on the Pi: `~/infant/research`
- MQTT broker (Mosquitto) on the Pi: user `shalini`, settings `/etc/mosquitto/conf.d/infant.conf`
- Ward Wi-Fi (router): `NICU`; fixed IP for the Pi reserved in the router (e.g. 192.168.0.10)
- Everything is programmed from the Pi (no laptop Arduino): `arduino-cli` with core `esp32:esp32`
  - ESP32-CAM: board `esp32:esp32:esp32cam`, flashed via Pi serial pins (`/dev/serial0`; IO0→GND while flashing)
  - Band: Seeed XIAO ESP32S3 Sense, board `esp32:esp32:XIAO_ESP32S3`, USB `/dev/ttyACM0`

## Hardware
Have: Raspberry Pi 4, Wi-Fi 6 router, MAX30102, DS18B20 ×2, MPU-6050, ESP32-CAM, LiPo 3.7 V 2500 mAh, TP4056.
To buy: XIAO ESP32S3 Sense (band controller + mic), second ESP32-CAM (exit door), 4.7 kΩ resistor, breadboard, jumpers.
The Nicla Vision is replaced by ESP32-CAM video → person detection on the Pi.

Bench wiring on the Pi: MAX30102 + MPU-6050 on I²C (pin 1 3.3 V, pin 6 GND, pin 3 SDA, pin 5 SCL; addresses 0x57, 0x68);
DS18B20 on 1-Wire (pin 17 3.3 V, pin 9 GND, pin 7 GPIO4 data, 4.7 kΩ data→3.3 V).

## Status (2 Jan 2027)
- Pi software installed per the setup guide (system tools, venv, Mosquitto, arduino-cli + esp32 core, libraries).
  The Pi may be running Ubuntu (GNOME desktop) rather than Raspberry Pi OS — check `/etc/os-release`; on Ubuntu,
  I²C/1-Wire/UART are enabled in `/boot/firmware/config.txt` if raspi-config did not work.
- First program: `hardware/sensors_test.py` (reads the three sensors; optional MQTT topic `infant/bench/vitals`).

## Plan (build order)
1. Sensors on the Pi (sensors_test.py) → 2. readings to MQTT + first dashboard → 3. ESP32-CAM cot camera + person
detection (ultralytics) + 30-s frame memory → 4. exit camera + photo on alert → 5. band on XIAO ESP32S3 (sensors, mic,
"I'm OK" every 5 s, Wi-Fi scan, on-band models from Papers 6–8, local buzzer, tamper check) → 6. NeoGuard web app
(FastAPI + SQLite, PWA): ward overview, alert cards with photos, approved moves, logins (nurse/security/admin), audit log.

Alert rule at the exit: every baby reaching the exit raises an alert with photo, even if the person looks like staff
(uniforms can be faked). Green = approved move registered; orange = looks like staff, no approved move ("verify now");
red = not staff ("abduction alarm"). Silence (missing "I'm OK" messages) is itself an alarm.
