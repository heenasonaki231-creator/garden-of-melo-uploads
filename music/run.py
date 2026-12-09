# Generates songs with ACE-Step 1.5 (MIT) on a CPU runner. Usage: run.py specs.json SHARD NSHARDS
import sys, json, os, time, subprocess, glob, shutil
os.makedirs('out', exist_ok=True)
class Tee:
    def __init__(s, f): s.f = open(f, 'a'); s.o = sys.__stdout__
    def write(s, x): s.o.write(x); s.f.write(x); s.f.flush()
    def flush(s): s.o.flush()
sys.stdout = Tee(f'out/log-{sys.argv[2]}.txt')
os.environ.setdefault('ACESTEP_GENERATION_TIMEOUT', '7200')
sys.path.insert(0, os.path.abspath('ace15'))
import torch; torch.set_num_threads(os.cpu_count())
from acestep.handler import AceStepHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music
_dm = None
def split_no_vocals(wav):
    global _dm
    import soundfile as sf, numpy as np
    from demucs.pretrained import get_model
    from demucs.apply import apply_model
    if _dm is None:
        _dm = get_model('htdemucs'); _dm.eval()
    a, sr = sf.read(wav, dtype='float32', always_2d=True)
    if sr != _dm.samplerate:
        import librosa
        a = librosa.resample(a.T, orig_sr=sr, target_sr=_dm.samplerate).T; sr = _dm.samplerate
    if a.shape[1] == 1: a = np.repeat(a, 2, 1)
    x = torch.from_numpy(a.T.copy())
    ref = x.mean(0); x = (x - ref.mean()) / (ref.std() + 1e-8)
    with torch.no_grad():
        src = apply_model(_dm, x[None], device='cpu', shifts=1, split=True, overlap=0.25)[0]
    src = src * (ref.std() + 1e-8) + ref.mean()
    keep = [i for i, n in enumerate(_dm.sources) if n != 'vocals']
    out = src[keep].sum(0).numpy().T
    p = wav + '.novox.wav'; sf.write(p, out, sr); return p
specs = json.load(open(sys.argv[1])); shard, n = int(sys.argv[2]), int(sys.argv[3])
jobs = [(s, 'Vocal' if s.get('lyrics') else 'Instrumental') for s in specs]
mine = [j for i, j in enumerate(jobs) if i % n == shard]
print('my jobs', [(s['id'], v) for s, v in mine], flush=True)
os.makedirs('out', exist_ok=True)
dit = AceStepHandler()
print(dit.initialize_service(project_root=os.path.abspath('ace15'), config_path='acestep-v15-turbo', device='cpu'), flush=True)
for s, ver in mine:
    name = f"{s['id']:02d} {s['title']} ({s['vibe']} vibe) - {ver}{s.get('tag', '')}"
    t = time.time()
    inst = ver == 'Instrumental'
    cap = s['caption'] + (', instrumental, no vocals' if inst else ', ' + s['voice'])
    p = GenerationParams(caption=cap, lyrics='[Instrumental]' if inst else s['lyrics'], instrumental=inst,
        bpm=s.get('bpm'), keyscale=s.get('key', ''), timesignature=str(s.get('ts', 4)),
        vocal_language='unknown' if inst else s['lang'], duration=s.get('duration', 75), inference_steps=8, shift=3.0,
        thinking=False, use_cot_metas=False, use_cot_caption=False, use_cot_language=False, seed=s.get('seed', 7) + (1 if inst else 0))
    c = GenerationConfig(batch_size=1, audio_format='wav', use_random_seed=False)
    d = f'tmp/{s["id"]}{ver}'; os.makedirs(d, exist_ok=True)
    try:
        r = generate_music(dit, None, p, c, save_dir=d)
        wav = (r.audios or [{}])[0].get('path') if r.success else None
        if not wav:
            wav = (glob.glob(d + '/**/*.wav', recursive=True) or [None])[0]
        def mp3(src, nm):
            subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', src, '-af', 'loudnorm=I=-14:TP=-1:LRA=11', '-ar', '44100', '-b:a', '320k', f'out/{nm}.mp3'], check=True)
        mp3(wav, name)
        print('DONE', name, round(time.time() - t), 's', flush=True)
        if not inst:  # same song without the singer: split stems with Demucs (MIT)
            nv = split_no_vocals(wav)
            mp3(nv, name.replace(' - Vocal', ' - Instrumental'))
            print('DONE instrumental', name, round(time.time() - t), 's', flush=True)
    except Exception as e:
        print('FAIL', name, repr(e)[:300], flush=True)
    shutil.rmtree(d, ignore_errors=True)
