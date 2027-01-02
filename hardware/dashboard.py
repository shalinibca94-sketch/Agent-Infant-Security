"""NeoGuard Stage 2 - first live dashboard on the Raspberry Pi.

Listens to the MQTT broker (topic infant/#) and shows the newest readings on a web page
that updates every 2 seconds: heart rate, temperature, movement, and a 2-minute heart-rate trend.

Run (second terminal, while sensors_test.py sends to the broker):
    cd ~/infant && source venv/bin/activate && python dashboard.py
Demo without any sensors or broker:  python dashboard.py --demo
Open:  http://shalini.local:8000   (on the Pi itself: http://localhost:8000)
Stop:  Ctrl+C
"""
import json
import math
import random
import sys
import threading
import time
from collections import deque
from getpass import getpass

import paho.mqtt.client as mqtt
import uvicorn
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse

STATE = {'latest': None, 'received': 0, 'last_time': None, 'broker': 'connecting', 'band': None}
HISTORY = deque(maxlen=60)                     # about 2 minutes at one reading every 2 s
LOCK = threading.Lock()


def on_connect(client, userdata, flags, reason_code, properties):
    STATE['broker'] = 'connected' if reason_code == 0 else f'refused ({reason_code})'
    client.subscribe('infant/#')


def on_message(client, userdata, msg):
    try:
        data = json.loads(msg.payload.decode())
    except (ValueError, UnicodeDecodeError):
        return
    with LOCK:
        if msg.topic.endswith('/raw'):                 # raw band data is for processor.py, not for display
            return
        if msg.topic.endswith('/status'):              # band's "I'm OK" / "offline" messages
            STATE['band'] = data
            if data.get('state') == 'online':
                STATE['last_time'] = time.time()
            return
        data['topic'] = msg.topic
        STATE['latest'] = data
        STATE['received'] += 1
        STATE['last_time'] = time.time()
        HISTORY.append({'t': data.get('time'), 'hr': data.get('heart_rate_bpm'),
                        'temp': data.get('temperature_c'), 'moving': data.get('moving')})


app = FastAPI(title='NeoGuard')


@app.get('/api/latest')
def latest():
    with LOCK:
        age = None if STATE['last_time'] is None else round(time.time() - STATE['last_time'], 1)
        return JSONResponse({'latest': STATE['latest'], 'received': STATE['received'],
                             'seconds_since_last': age, 'broker': STATE['broker'], 'band': STATE['band'],
                             'history': list(HISTORY)})


PAGE = """<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NeoGuard - NICU</title>
<style>
body{font-family:system-ui,Arial,sans-serif;margin:0;background:#f4f5f7;color:#1d1d1f}
header{background:#1f3b57;color:#fff;padding:14px 20px;display:flex;justify-content:space-between;align-items:center}
header h1{font-size:20px;margin:0;font-weight:600}
#status{font-size:14px}
main{max-width:900px;margin:20px auto;padding:0 16px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(190px,1fr));gap:14px}
.card{background:#fff;border-radius:12px;padding:16px 18px;border:1px solid #e2e4e8}
.label{font-size:13px;color:#666}
.value{font-size:34px;font-weight:600;margin-top:6px}
.unit{font-size:15px;color:#666;font-weight:400}
.ok{color:#1b7f3b}.warn{color:#b26a00}.bad{color:#c0392b}
#chartbox{background:#fff;border-radius:12px;border:1px solid #e2e4e8;padding:16px 18px;margin-top:14px}
svg{width:100%;height:180px}
.small{font-size:12px;color:#777;margin-top:10px}
</style></head><body>
<header><h1>NeoGuard &middot; NICU &middot; Cot 1 (bench test)</h1><span id="status">connecting...</span></header>
<main>
<div class="cards">
 <div class="card"><div class="label">Heart rate</div><div class="value" id="hr">--<span class="unit"> bpm</span></div></div>
 <div class="card"><div class="label">Skin temperature</div><div class="value" id="temp">--<span class="unit"> &deg;C</span></div></div>
 <div class="card"><div class="label">Movement</div><div class="value" id="move">--</div></div>
 <div class="card"><div class="label">Band on skin</div><div class="value" id="skin">--</div></div>
</div>
<div id="chartbox"><div class="label">Heart rate, last 2 minutes</div>
<svg id="chart" viewBox="0 0 600 180" preserveAspectRatio="none"></svg>
<div class="small" id="info"></div></div>
</main>
<script>
function setText(id, html, cls){const e=document.getElementById(id); e.innerHTML=html; e.className='value '+(cls||'');}
function draw(hist){
  const svg=document.getElementById('chart'); const pts=hist.map(h=>h.hr).map(v=>v==null?null:v);
  const vals=pts.filter(v=>v!=null); let out='';
  const lo=Math.min(60,...vals)-10, hi=Math.max(180,...vals)+10;
  [80,100,120,140,160].forEach(g=>{const y=180-(g-lo)/(hi-lo)*180;
    out+=`<line x1="0" x2="600" y1="${y}" y2="${y}" stroke="#eee"/><text x="4" y="${y-3}" font-size="11" fill="#999">${g}</text>`;});
  const yb=180-(100-lo)/(hi-lo)*180;
  out+=`<line x1="0" x2="600" y1="${yb}" y2="${yb}" stroke="#c0392b" stroke-dasharray="5 4"/><text x="540" y="${yb-4}" font-size="11" fill="#c0392b">100 bpm</text>`;
  let d=''; pts.forEach((v,i)=>{ if(v==null) return; const x=i/(Math.max(pts.length-1,1))*600, y=180-(v-lo)/(hi-lo)*180; d+=(d?' L':'M')+x.toFixed(1)+' '+y.toFixed(1);});
  if(d) out+=`<path d="${d}" fill="none" stroke="#1f6fb2" stroke-width="2.5"/>`;
  svg.innerHTML=out;
}
async function tick(){
  try{
    const r=await fetch('/api/latest'); const j=await r.json(); const s=j.latest;
    const stale = j.seconds_since_last==null || j.seconds_since_last>10;
    const band = j.band ? (' | band '+j.band.state+(j.band.rssi!=null?' ('+j.band.rssi+' dBm)':'')) : '';
    document.getElementById('status').textContent = 'Broker: '+j.broker+band+(stale?' | NO DATA from band':' | live');
    document.getElementById('status').style.color = stale ? '#ffb4a8' : '#b6f0c4';
    if(s){
      const hr=s.heart_rate_bpm;
      setText('hr', (hr??'--')+'<span class="unit"> bpm</span>', hr==null?'':(hr<100?'bad':'ok'));
      setText('temp', (s.temperature_c??'--')+'<span class="unit"> &deg;C</span>', '');
      setText('move', s.moving?'Moving':'Still', s.moving?'warn':'ok');
      setText('skin', s.skin_on_sensor?'Yes':'No', s.skin_on_sensor?'ok':'warn');
    }
    draw(j.history);
    document.getElementById('info').textContent = `Readings received: ${j.received}` + (j.seconds_since_last!=null?` | last ${j.seconds_since_last} s ago`:'');
  }catch(e){ document.getElementById('status').textContent='Dashboard server not reachable'; }
}
tick(); setInterval(tick, 2000);
</script></body></html>"""


@app.get('/', response_class=HTMLResponse)
def index():
    return PAGE


class _Msg:
    def __init__(self, topic, payload): self.topic, self.payload = topic, payload


def demo_feed():
    """Simulated infant readings (no hardware): HR around 140 bpm with a short dip below 100 every ~90 s."""
    t0 = time.time()
    while True:
        t = time.time() - t0
        hr = 140 + 6 * math.sin(t / 7) + random.gauss(0, 2)
        if 80 <= (t % 90) < 92:
            hr = 88 + random.gauss(0, 3)                      # simulated bradycardia episode
        msg = {'time': time.strftime('%H:%M:%S'), 'heart_rate_bpm': round(hr),
               'skin_on_sensor': True, 'temperature_c': round(36.5 + 0.1 * math.sin(t / 30), 2),
               'moving': random.random() < 0.15, 'accel_g': [0, 0, 1]}
        STATE['broker'] = 'DEMO (simulated data)'
        on_message(None, None, _Msg('infant/demo/vitals', json.dumps(msg).encode()))
        time.sleep(2)


def main():
    if '--demo' in sys.argv:
        threading.Thread(target=demo_feed, daemon=True).start()
        print('DEMO mode (simulated readings, no sensors or broker needed).')
        print('Open http://shalini.local:8000 (or http://localhost:8000 on the Pi). Ctrl+C to stop.')
        uvicorn.run(app, host='0.0.0.0', port=8000, log_level='warning')
        return
    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)
    client.username_pw_set('shalini', getpass('Broker password: '))
    client.on_connect, client.on_message = on_connect, on_message
    try:
        client.connect('localhost', 1883)
    except OSError as e:
        print(f'Could not reach the MQTT broker ({e}). Start it with: sudo systemctl start mosquitto')
        return
    client.loop_start()
    print('Dashboard running: open http://shalini.local:8000 (or http://localhost:8000 on the Pi). Ctrl+C to stop.')
    try:
        uvicorn.run(app, host='0.0.0.0', port=8000, log_level='warning')
    finally:
        client.loop_stop(); client.disconnect()


if __name__ == '__main__':
    main()
