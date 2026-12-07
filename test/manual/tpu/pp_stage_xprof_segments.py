"""t2seg.py <pkl> [seq]: one stage step from the xprof, split at the kernels: after-attention ops (RPA end -> gmm silu),
between-gmm, after-MoE/front (gmm None -> next RPA). Prints totals per segment and, with seq, one layer's op list."""
import pickle,re,sys,collections
d=pickle.load(open(sys.argv[1],'rb')); pl=d['/device:TPU:0']
key=lambda n:[k for k in pl if k[0]==n][0]
mods=[(o/1e9,du/1e9,n) for n,o,du in pl[key('XLA Modules')][1]]
o0,du0,mn=sorted([m for m in mods if 'pp_stage' in m[2] or m[1]>20],key=lambda m:m[0])[-1]
ops=sorted((o/1e9,du/1e9,n) for n,o,du in pl[key('XLA Ops')][1] if o0<=o/1e9<o0+du0)
print('module %.2f ms, %d ops, sum %.2f'%(du0,len(ops),sum(x[1] for x in ops)))
def kind(n):
    if n.startswith('RPA'): return 'rpa'
    if 'gmm_v' in n: return 'gmm_silu' if 'act_silu' in n else 'gmm_none'
    if 'muse_pp_' in n: return 'ppk'
    return 'x'
seg='front'; tot=collections.Counter(); cnt=collections.Counter(); fam=collections.defaultdict(collections.Counter); layer=-1; seqs=collections.defaultdict(list)
for o,du,n in ops:
    k=kind(n)
    if k=='rpa': layer+=1; tot['rpa']+=du; seg='postattn'; continue
    if k=='gmm_silu': tot['gmm']+=du; seg='midgmm'; continue
    if k=='gmm_none': tot['gmm']+=du; seg='postmoe_front'; continue
    tot[seg]+=du; cnt[seg]+=1; f=re.sub(r'\d+','#',re.sub(r'\.\d+$','',n))[:60]; fam[seg][f]+=du
    seqs[(layer,seg)].append((o-o0,du,n))
for s in ('rpa','gmm','front','postattn','midgmm','postmoe_front'): print('%-14s %8.2f ms  n=%d'%(s,tot[s],cnt[s]))
for s in ('postattn','postmoe_front','front'):
    print('--',s); 
    for f,v in fam[s].most_common(12): print('   %7.2f ms %s'%(v,f))
if len(sys.argv)>2:
    L=int(sys.argv[3]) if len(sys.argv)>3 else 2
    print('-- layer',L,'postattn ops >= 15 us')
    for o,du,n in seqs[(L,'postattn')]:
        if du>=0.015: print('   %9.3f %7.3f %s'%(o,du,n[:90]))
