"""Cross-check the four development totals via a separate edit-count implementation."""
from pathlib import Path
import sys,json
import conversion as c

def counts(ref,hyp):
    prev=[(i,0,0,i) for i in range(len(hyp)+1)]
    for i,r in enumerate(ref,1):
        row=[(i,0,i,0)]
        for j,h in enumerate(hyp,1):
            q,s,d,a=prev[j-1]
            diag=(q+(r!=h),s+(r!=h),d,a)
            q,s,d,a=prev[j]
            delete=(q+1,s,d+1,a)
            q,s,d,a=row[-1]
            insert=(q+1,s,d,a+1)
            row.append(min([diag,delete,insert],key=lambda x:x[0]))
        prev=row
    return prev[-1]

def audit(root):
    train,dev=(c.dataset(root,s) for s in ('train','dev'))
    out={}
    for name,rows in [('train',train),('dev',dev)]:
        pairs=[(r['source_reference'].split(),r['mixed_script_draft'].split()) for r,*_ in rows]
        assert all(len(x)==len(y) for x,y in pairs)
        out[name]=dict(changes=sum(u!=v for x,y in pairs for u,v in zip(x,y)),
                       tokens=sum(len(x) for x,y in pairs), districts=len({r['district'] for r,*_ in rows}),
                       duration_quartiles=c.np.quantile([float(r['duration_s']) for r,*_ in rows],[.25,.5,.75]).tolist(),
                       word_quartiles=c.np.quantile([len(ref) for _,ref,*_ in rows],[.25,.5,.75]).tolist())
    for col in (2,3):
        lex=c.fit(train,col)
        for use in (False,True):
            totals=[counts(r[1],[lex.get(w,w) if use else w for w in r[col]]) for r in dev]
            out[str(col-1+2*int(use))]=dict(zip(['E','S','D','I'],map(sum,zip(*totals))))
    return out
if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1])),indent=2))
