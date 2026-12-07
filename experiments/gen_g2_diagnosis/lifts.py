import numpy as np, glob, json, sys
base='outputs/gen_g0/g0_20261109/arms/A1/benchmark/step_126900'
for o in sys.argv[1:]:
    f=glob.glob(f'{base}/trial_{int(o):04d}_*')[0]
    t=np.load(f+'/trace.npz'); ep=json.load(open(f+'/episode.json'))
    rise=t['props_xyz'][:,0,2]-t['props_xyz'][0,0,2]; c=t['finger_contact']; g=t['applied_action'][:,7]<=127
    xy=t['props_xyz'][:,0,:2]
    # print every 25 ticks: rise, contact, closed, xy
    print(o, ep['object'], ep['level'], ep['placed_bin'], 'bin', ep['bin'])
    s=' '.join(f"{i}:{rise[i]*100:.0f}{'C' if c[i] else ''}{'g' if g[i] else ''}" for i in range(0,len(rise),25))
    print('  ',s)
