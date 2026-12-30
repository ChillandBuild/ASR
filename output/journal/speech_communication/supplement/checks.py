"""Sensitivity to tokenization and common replacements. Run as for conversion.py."""
import conversion as c
import collections,sys,json
from pathlib import Path
def check(root):
    split=c.tokens
    out=[]
    for mode in ['split','join']:
        if mode=='join':
            c.tokens=lambda s:split(s.translate(str.maketrans('','',"'’-")))
        a,b=[c.dataset(root,k) for k in ('train','dev')]
        maps=[c.fit(a,i) for i in (2,3)]
        e=c.measure(b,maps)
        x=c.summary(b,e)
        x['mode']=mode
        counts=collections.Counter((w,maps[0][w]) for r in b for w in r[2] if w in maps[0])
        x['changed']=sum(counts.values())
        x['tokens']=sum(len(r[2]) for r in b)
        x['most_common']=counts.most_common(5)
        x['mem']=maps[0].get('mem','mem')
        pairs=collections.Counter()
        for _,ref,src,_ in b:
            pairs.update(t for z,t in c.distance(src,ref,True) if z=='mem')
        x['mem_top']=pairs.most_common(3)
        exc={w for (w,v),n in counts.most_common(5)}
        x['without_top_5']=sum(c.distance(ref,[maps[0].get(w,w) if w not in exc else w for w in src]) for _,ref,src,_ in b)
        out.append(x)
    c.tokens=split
    return out
if __name__=='__main__':
    print(json.dumps(check(Path(sys.argv[1])),indent=2))
