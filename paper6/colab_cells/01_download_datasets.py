# %% Paper 6 · Cell 1b — download the datasets (run after Cell 1a login)
# Large archives are kept on Google Drive (download once); audio is unpacked to the fast local disk each session.
import os, glob, zipfile, tarfile, shutil, subprocess, urllib.request, time
from huggingface_hub import snapshot_download

DRIVE = '/content/drive/MyDrive/paper6_data'; LOCAL = '/content/data'
os.makedirs(DRIVE, exist_ok=True); os.makedirs(LOCAL, exist_ok=True)
t0 = time.time()

def fetch(url, name):
    dst = f'{DRIVE}/{name}'
    if not os.path.exists(dst):
        print('downloading', name, '...'); urllib.request.urlretrieve(url, dst)
    return dst

def unpack(archive, out):
    os.makedirs(out, exist_ok=True)
    if archive.endswith('.zip'): zipfile.ZipFile(archive).extractall(out)
    else: tarfile.open(archive).extractall(out)

# 1) CryCeleb2023 (hospital newborn cries, 578 MB, gated: your access is approved)
cc = f'{DRIVE}/cryceleb'
snapshot_download('Ubenwa/CryCeleb2023', repo_type='dataset', local_dir=cc)
for z in glob.glob(f'{cc}/**/*.zip', recursive=True): unpack(z, f'{LOCAL}/cryceleb')
for f in glob.glob(f'{cc}/*.csv'): shutil.copy(f, f'{LOCAL}/cryceleb/')
if os.path.isdir(f'{cc}/audio') and not os.path.isdir(f'{LOCAL}/cryceleb/audio'):
    shutil.copytree(f'{cc}/audio', f'{LOCAL}/cryceleb/audio')
print(f'1/4 CryCeleb2023 ready ({time.time()-t0:.0f} s)')

# 2) Donate-a-Cry (crowd-sourced cries with reason labels, small)
if not os.path.isdir(f'{LOCAL}/donateacry'):
    subprocess.run(['git', 'clone', '-q', 'https://github.com/gveres/donateacry-corpus', f'{LOCAL}/donateacry'], check=True)
print(f'2/4 Donate-a-Cry ready ({time.time()-t0:.0f} s)')

# 3) ESC-50 (environmental sounds: non-cry negatives and noise)
unpack(fetch('https://github.com/karolpiczak/ESC-50/archive/master.zip', 'ESC-50.zip'), f'{LOCAL}/esc50')
print(f'3/4 ESC-50 ready ({time.time()-t0:.0f} s)')

# 4) LibriSpeech dev-clean (adult speech, used as ward-speech noise, 337 MB)
unpack(fetch('https://www.openslr.org/resources/12/dev-clean.tar.gz', 'librispeech_dev_clean.tar.gz'), f'{LOCAL}/speech')
print(f'4/4 LibriSpeech dev-clean ready ({time.time()-t0:.0f} s)')

# ---- summary
def n_audio(p): return sum(len(glob.glob(f'{p}/**/*.{e}', recursive=True)) for e in ('wav', 'flac', 'ogg', 'caf', '3gp'))
for name in ['cryceleb', 'donateacry', 'esc50', 'speech']:
    print(f'{name:12s} {n_audio(f"{LOCAL}/{name}"):6d} audio files')
print('CryCeleb files:', sorted(os.listdir(cc))[:10])
print('Donate-a-Cry folders:', sorted(os.listdir(f'{LOCAL}/donateacry'))[:10])
