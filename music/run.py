# Generates songs with ACE-Step 1.5 (MIT) on a CPU runner. Usage: run.py specs.json SHARD NSHARDS
import sys, json, os, time, subprocess, glob, shutil
os.environ.setdefault('ACESTEP_GENERATION_TIMEOUT', '7200')
sys.path.insert(0, os.path.abspath('ace15'))
import torch; torch.set_num_threads(os.cpu_count())
from acestep.handler import AceStepHandler
from acestep.inference import GenerationParams, GenerationConfig, generate_music
specs = json.load(open(sys.argv[1])); shard, n = int(sys.argv[2]), int(sys.argv[3])
jobs = []
for s in specs:
    if s.get('lyrics'):
        jobs.append((s, 'Vocal'))
    jobs.append((s, 'Instrumental'))
mine = [j for i, j in enumerate(jobs) if i % n == shard]
print('my jobs', [(s['id'], v) for s, v in mine], flush=True)
os.makedirs('out', exist_ok=True)
dit = AceStepHandler()
print(dit.initialize_service(project_root=os.path.abspath('ace15'), config_path='acestep-v15-turbo', device='cpu'), flush=True)
for s, ver in mine:
    name = f"{s['id']:02d} {s['title']} ({s['vibe']} vibe) - {ver}"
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
        subprocess.run(['ffmpeg', '-y', '-loglevel', 'error', '-i', wav, '-af', 'loudnorm=I=-14:TP=-1:LRA=11', '-ar', '44100', '-b:a', '320k', f'out/{name}.mp3'], check=True)
        print('DONE', name, round(time.time() - t), 's', flush=True)
    except Exception as e:
        print('FAIL', name, repr(e)[:300], flush=True)
    shutil.rmtree(d, ignore_errors=True)
