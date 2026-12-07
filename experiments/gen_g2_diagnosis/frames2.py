import av, sys, glob
from PIL import Image
base='outputs/gen_g0/g0_20261109/arms/A1/benchmark/step_126900'
o, ts = sys.argv[1], [int(x) for x in sys.argv[2].split(',')]
folder = glob.glob(f'{base}/trial_{int(o):04d}_*')[0]
fr={}
with av.open(folder+'/cameras.mp4') as c:
    for i,f in enumerate(c.decode(video=0)):
        if i in ts: fr[i]=f.to_image()
        if i>max(ts): break
w=Image.new('RGB',(1024,512*len(ts)))
for k,t in enumerate(ts): w.paste(fr[t],(0,512*k))
w.resize((512,256*len(ts))).save(f'/diag/f2_{o}.png')
