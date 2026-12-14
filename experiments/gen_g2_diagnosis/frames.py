import av, sys, glob, json
from PIL import Image
base='outputs/gen_g0/g0_20261109/arms/A1/benchmark/step_126900'
for spec in sys.argv[1:]:
    ordinal, offs = spec.split(':')
    folder = glob.glob(f'{base}/trial_{int(ordinal):04d}_*')[0]
    ep = json.load(open(folder+'/episode.json'))
    ticks = [ep['disturbance_tick'] + int(o) for o in offs.split(',')]
    frames = {}
    with av.open(folder+'/cameras.mp4') as c:
        for i, f in enumerate(c.decode(video=0)):
            if i in ticks: frames[i] = f.to_image()
            if i > max(ticks): break
    w = Image.new('RGB', (1024, 512*len(ticks)))
    for k, t in enumerate(ticks): w.paste(frames[t], (0, 512*k))
    w.resize((512, 256*len(ticks))).save(f'/diag/frame_{ordinal}.png')
    print(ordinal, ep['object'], ticks)
