/*
  NeoGuard band prototype on the ESP32-CAM (AI-Thinker, ESP32-S module).
  The camera is not used here: the board acts as the baby band and sends readings over Wi-Fi
  to the Raspberry Pi's MQTT broker, exactly like sensors_test.py does on the Pi.

  Wiring (ESP32-CAM pin -> sensor):
    3V3  -> MAX30102 VIN          GND -> MAX30102 GND
    IO15 -> MAX30102 SDA          IO14 -> MAX30102 SCL
    VCC  -> MPU-6050 VCC (3.3 V)  GND -> MPU-6050 GND      (optional)
    IO15 / IO14 also to MPU-6050 SDA / SCL if you can join the wires (breadboard or soldered)
    3V3  -> DS18B20 red (shared)  GND -> DS18B20 black     IO13 -> DS18B20 yellow (+4.7 kOhm to 3V3)
  Do NOT use IO12 (boot problems), IO4 (flash LED) or IO16 (memory chip).

  Messages (to the Pi at PI_IP:1883, user shalini):
    infant/cot1/vitals  every 2 s : heart rate, temperature, movement
    infant/cot1/status  every 5 s : "online", Wi-Fi signal, uptime; "offline" is sent by the broker if the band goes silent
*/
#include <WiFi.h>
#include <Wire.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include "MAX30105.h"
#include "heartRate.h"
#include <Adafruit_MPU6050.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "driver/gpio.h"

// ------------ CHANGE THESE FOUR LINES ------------
const char* WIFI_SSID = "NICU";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* PI_IP     = "192.168.0.10";        // the Raspberry Pi's IP (hostname -I on the Pi)
const char* MQTT_PASS = "YOUR_BROKER_PASSWORD";
// -------------------------------------------------
const char* MQTT_USER = "shalini";
const char* COT       = "cot1";
const int SDA_PIN = 15, SCL_PIN = 14, DS_PIN = 13, RED_LED = 33;   // red LED on the back, on = LOW

WiFiClient net; PubSubClient mqtt(net);
MAX30105 max3; bool haveMax = false;
Adafruit_MPU6050 mpu; bool haveMpu = false;
OneWire ow(DS_PIN); DallasTemperature ds(&ow);
char topicVitals[40], topicStatus[40];

const byte RATE_N = 6; byte rates[RATE_N]; byte rateSpot = 0; long lastBeat = 0; int bpmAvg = 0;
unsigned long tVitals = 0, tStatus = 0;

void connectWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.mode(WIFI_STA); WiFi.begin(WIFI_SSID, WIFI_PASS);
  Serial.print("Wi-Fi");
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) { delay(500); Serial.print("."); digitalWrite(RED_LED, i % 2); }
  Serial.println(WiFi.status() == WL_CONNECTED ? " connected, IP " + WiFi.localIP().toString() : " FAILED (check name/password, 2.4 GHz)");
}

void connectMqtt() {
  if (mqtt.connected() || WiFi.status() != WL_CONNECTED) return;
  String id = String("band-") + COT;
  // last will: if the band disappears, the broker publishes "offline" for it
  if (mqtt.connect(id.c_str(), MQTT_USER, MQTT_PASS, topicStatus, 1, true, "{\"state\":\"offline\"}")) {
    Serial.println("MQTT connected to the Pi");
    mqtt.publish(topicStatus, "{\"state\":\"online\"}", true);
  } else {
    Serial.printf("MQTT failed (state %d) - check PI_IP and MQTT_PASS\n", mqtt.state());
  }
}

void setup() {
  Serial.begin(115200); delay(300);
  pinMode(RED_LED, OUTPUT); digitalWrite(RED_LED, HIGH);
  snprintf(topicVitals, sizeof topicVitals, "infant/%s/vitals", COT);
  snprintf(topicStatus, sizeof topicStatus, "infant/%s/status", COT);
  Wire.begin(SDA_PIN, SCL_PIN, 400000);
  haveMax = max3.begin(Wire, I2C_SPEED_FAST);
  if (haveMax) { max3.setup(); max3.setPulseAmplitudeRed(0x0A); max3.setPulseAmplitudeGreen(0); }
  haveMpu = mpu.begin(0x68, &Wire);
  ds.begin(); ds.setWaitForConversion(false); ds.requestTemperatures();
  gpio_pullup_en((gpio_num_t)DS_PIN);                 // weak built-in pull-up (a real 4.7 kOhm is better)
  Serial.printf("MAX30102 %s, MPU-6050 %s, DS18B20 %d found\n", haveMax ? "OK" : "NOT FOUND", haveMpu ? "OK" : "NOT FOUND", ds.getDeviceCount());
  mqtt.setServer(PI_IP, 1883); mqtt.setBufferSize(512); mqtt.setKeepAlive(10);
  connectWifi(); connectMqtt();
}

void loop() {
  long ir = 0;
  if (haveMax) {                                      // beat detection needs fast, regular reads
    ir = max3.getIR();
    if (ir > 50000 && checkForBeat(ir)) {
      long d = millis() - lastBeat; lastBeat = millis();
      float bpm = 60.0 / (d / 1000.0);
      if (bpm > 40 && bpm < 220) {
        rates[rateSpot++] = (byte)bpm; rateSpot %= RATE_N;
        int s = 0; for (byte i = 0; i < RATE_N; i++) s += rates[i]; bpmAvg = s / RATE_N;
      }
    }
    if (ir < 50000) { bpmAvg = 0; memset(rates, 0, sizeof rates); }
  }
  unsigned long now = millis();
  if (now - tVitals >= 2000) {
    tVitals = now;
    connectWifi(); connectMqtt();
    JsonDocument doc;
    char ts[12]; unsigned long s = now / 1000; snprintf(ts, sizeof ts, "%02lu:%02lu:%02lu", s / 3600, (s / 60) % 60, s % 60);
    doc["time"] = ts;
    if (haveMax && ir > 50000 && bpmAvg > 0 && millis() - lastBeat < 3000) doc["heart_rate_bpm"] = bpmAvg; else doc["heart_rate_bpm"] = nullptr;
    doc["skin_on_sensor"] = haveMax && ir > 50000;
    float t = ds.getTempCByIndex(0); ds.requestTemperatures();
    if (t > -100 && t < 80) doc["temperature_c"] = round(t * 100) / 100.0; else doc["temperature_c"] = nullptr;
    bool moving = false;
    if (haveMpu) {
      sensors_event_t a, g, tmp; mpu.getEvent(&a, &g, &tmp);
      float gmag = sqrt(a.acceleration.x * a.acceleration.x + a.acceleration.y * a.acceleration.y + a.acceleration.z * a.acceleration.z) / 9.81;
      float rot = max(max(fabs(g.gyro.x), fabs(g.gyro.y)), fabs(g.gyro.z)) * 57.3;
      moving = fabs(gmag - 1.0) > 0.15 || rot > 30;
    }
    doc["moving"] = moving;
    doc["source"] = "band-esp32cam";
    char buf[256]; size_t n = serializeJson(doc, buf);
    bool ok = mqtt.connected() && mqtt.publish(topicVitals, buf, n);
    Serial.printf("%s %s\n", buf, ok ? "-> sent" : "-> NOT sent");
    digitalWrite(RED_LED, ok ? LOW : HIGH);           // red LED on = sending to the Pi
  }
  if (now - tStatus >= 5000 && mqtt.connected()) {
    tStatus = now;
    char st[120]; snprintf(st, sizeof st, "{\"state\":\"online\",\"rssi\":%d,\"uptime_s\":%lu}", WiFi.RSSI(), now / 1000);
    mqtt.publish(topicStatus, st, true);
  }
  mqtt.loop();
}
