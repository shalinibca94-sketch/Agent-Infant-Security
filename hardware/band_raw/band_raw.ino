/*
  NeoGuard band on the ESP32-CAM - "raw data" version.
  All sensors are on the ESP32-CAM; it sends RAW readings over Wi-Fi to the Raspberry Pi,
  and the Pi does all the processing (heart rate, movement, alerts) with processor.py.
  After the first (wired) upload, new versions can be loaded over Wi-Fi (OTA) - no wires needed.

  Wiring (ESP32-CAM pin -> sensor):
    3V3  -> MAX30102 VIN        GND -> MAX30102 GND
    VCC  -> MPU-6050 VCC        GND -> MPU-6050 GND      (VCC pin gives 3.3 V on AI-Thinker boards)
    IO15 -> SDA of MAX30102 AND MPU-6050 (join the two wires)
    IO14 -> SCL of MAX30102 AND MPU-6050 (join the two wires)
    IO2  -> DS18B20 red (power, set to 3.3 V by this program)
    IO13 -> DS18B20 yellow (data)   GND -> DS18B20 black   4.7 kOhm between yellow and red
  Do NOT use IO12, IO4 or IO16.

  Topics: infant/cot1/raw (every 1 s), infant/cot1/status (every 5 s, "offline" via last will)
*/
#include <WiFi.h>
#include <Wire.h>
#include <ArduinoOTA.h>
#include <PubSubClient.h>
#include <ArduinoJson.h>
#include "MAX30105.h"
#include <Adafruit_MPU6050.h>
#include <OneWire.h>
#include <DallasTemperature.h>
#include "driver/gpio.h"

// ------------ CHANGE THESE FIVE LINES ------------
const char* WIFI_SSID = "NICU";
const char* WIFI_PASS = "YOUR_WIFI_PASSWORD";
const char* PI_IP     = "192.168.0.10";
const char* MQTT_PASS = "YOUR_BROKER_PASSWORD";
const char* OTA_PASS  = "YOUR_OTA_PASSWORD";      // needed to load new versions over Wi-Fi
// -------------------------------------------------
const char* MQTT_USER = "shalini";
const char* COT = "cot1";
const int SDA_PIN = 15, SCL_PIN = 14, DS_PIN = 13, DS_PWR = 2, RED_LED = 33;

WiFiClient net; PubSubClient mqtt(net);
MAX30105 max3; bool haveMax = false;
Adafruit_MPU6050 mpu; bool haveMpu = false;
OneWire ow(DS_PIN); DallasTemperature ds(&ow);
char tRaw[40], tStatus[40];

const int FS = 100, N = 100;                      // MAX30102: 100 samples/s, sent once per second
uint32_t irBuf[N], redBuf[N]; int nPpg = 0;
const int MN = 20;                                 // MPU-6050: 20 samples/s
float mpuBuf[MN][6]; int nMpu = 0;
unsigned long tSend = 0, tMpu = 0, tStatusMs = 0, seq = 0; float lastTemp = NAN;

void connectWifi() {
  if (WiFi.status() == WL_CONNECTED) return;
  WiFi.mode(WIFI_STA); WiFi.begin(WIFI_SSID, WIFI_PASS);
  for (int i = 0; i < 40 && WiFi.status() != WL_CONNECTED; i++) delay(250);
  Serial.println(WiFi.status() == WL_CONNECTED ? "Wi-Fi connected, IP " + WiFi.localIP().toString() : "Wi-Fi FAILED");
}
void connectMqtt() {
  if (mqtt.connected() || WiFi.status() != WL_CONNECTED) return;
  if (mqtt.connect((String("band-") + COT).c_str(), MQTT_USER, MQTT_PASS, tStatus, 1, true, "{\"state\":\"offline\"}")) {
    mqtt.publish(tStatus, "{\"state\":\"online\"}", true); Serial.println("MQTT connected to the Pi");
  } else Serial.printf("MQTT failed (state %d)\n", mqtt.state());
}

void setup() {
  Serial.begin(115200); delay(200);
  pinMode(RED_LED, OUTPUT); digitalWrite(RED_LED, HIGH);
  pinMode(DS_PWR, OUTPUT); digitalWrite(DS_PWR, HIGH);     // 3.3 V for the DS18B20
  snprintf(tRaw, sizeof tRaw, "infant/%s/raw", COT); snprintf(tStatus, sizeof tStatus, "infant/%s/status", COT);
  Wire.begin(SDA_PIN, SCL_PIN, 400000);
  haveMax = max3.begin(Wire, I2C_SPEED_FAST);
  if (haveMax) max3.setup(0x1F, 4, 2, 400, 411, 4096);    // red+IR, 400 Hz with 4x averaging = 100 Hz
  haveMpu = mpu.begin(0x68, &Wire);
  ds.begin(); ds.setWaitForConversion(false); ds.requestTemperatures();
  gpio_pullup_en((gpio_num_t)DS_PIN);
  Serial.printf("MAX30102 %s, MPU-6050 %s, DS18B20 %d\n", haveMax ? "OK" : "missing", haveMpu ? "OK" : "missing", ds.getDeviceCount());
  connectWifi();
  ArduinoOTA.setHostname((String("band-") + COT).c_str()); ArduinoOTA.setPassword(OTA_PASS); ArduinoOTA.begin();
  mqtt.setServer(PI_IP, 1883); mqtt.setBufferSize(4096); mqtt.setKeepAlive(10);
  connectMqtt();
}

void loop() {
  ArduinoOTA.handle();
  if (haveMax) {                                           // collect every PPG sample
    max3.check();
    while (max3.available()) {
      if (nPpg < N) { irBuf[nPpg] = max3.getFIFOIR(); redBuf[nPpg] = max3.getFIFORed(); nPpg++; }
      max3.nextSample();
    }
  }
  unsigned long now = millis();
  if (haveMpu && now - tMpu >= 1000 / MN && nMpu < MN) {
    tMpu = now; sensors_event_t a, g, t; mpu.getEvent(&a, &g, &t);
    float v[6] = {a.acceleration.x, a.acceleration.y, a.acceleration.z, g.gyro.x, g.gyro.y, g.gyro.z};
    memcpy(mpuBuf[nMpu++], v, sizeof v);
  }
  if (now - tSend >= 1000) {                               // send one raw packet per second
    tSend = now; connectWifi(); connectMqtt();
    float t = ds.getTempCByIndex(0); ds.requestTemperatures(); if (t > -100 && t < 80) lastTemp = t; else lastTemp = NAN;
    JsonDocument doc;
    doc["seq"] = seq++; doc["ms"] = now; doc["fs"] = FS;
    JsonArray ir = doc["ir"].to<JsonArray>(); JsonArray red = doc["red"].to<JsonArray>();
    for (int i = 0; i < nPpg; i++) { ir.add(irBuf[i]); red.add(redBuf[i]); }
    JsonArray m = doc["mpu"].to<JsonArray>();                // rows of ax, ay, az (m/s2), gx, gy, gz (rad/s)
    for (int i = 0; i < nMpu; i++) { JsonArray r = m.add<JsonArray>(); for (int k = 0; k < 6; k++) r.add(round(mpuBuf[i][k] * 1000) / 1000.0); }
    if (isnan(lastTemp)) doc["temp_c"] = nullptr; else doc["temp_c"] = lastTemp;
    doc["have"] = String(haveMax ? "M" : "-") + (haveMpu ? "I" : "-") + (ds.getDeviceCount() ? "T" : "-");
    static char buf[4096]; size_t n = serializeJson(doc, buf, sizeof buf);
    bool ok = mqtt.connected() && mqtt.publish(tRaw, (uint8_t*)buf, n, false);
    Serial.printf("raw #%lu: %d PPG, %d motion samples, %u bytes %s\n", seq - 1, nPpg, nMpu, (unsigned)n, ok ? "sent" : "NOT sent");
    digitalWrite(RED_LED, ok ? LOW : HIGH);
    nPpg = 0; nMpu = 0;
  }
  if (now - tStatusMs >= 5000 && mqtt.connected()) {
    tStatusMs = now; char st[120];
    snprintf(st, sizeof st, "{\"state\":\"online\",\"rssi\":%d,\"uptime_s\":%lu}", WiFi.RSSI(), now / 1000);
    mqtt.publish(tStatus, st, true);
  }
  mqtt.loop();
}
