"""Reproduce the text-only experiment. Requires the authorised candidate and draft files."""
from pathlib import Path
import csv, sys, unicodedata, json, collections
import numpy as np
from translit import romanise

def tokens(s):
    return ''.join(' ' if unicodedata.category(c).startswith('P') else c for c in s.lower()).split()

def read(path):
    with path.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def dataset(root,split):
    candidates=read(root/(split+'_candidates.csv'))
    source={r['clip_id']:r for r in candidates}
    assert len(candidates)==len(source)
    drafts=[r for path in sorted((root/'transcription/batches'/split).glob('*_drafts.csv')) for r in read(path)]
    assert len({r['clip_id'] for r in drafts})==len(drafts)
    out=[]
    for draft in drafts:
        if draft['audio_issue']!='none': continue
        row=source[draft['clip_id']]
        ref=tokens(draft['roman_transcript'])
        assert ref and row['recording_id'] and row['speaker_id']
        out.append((row,ref,*[tokens(romanise(row[k])) for k in ('source_reference','mixed_script_draft')]))
    return out

def cluster(data):
    parent={}
    def find(n):
        parent.setdefault(n,n)
        while parent[n]!=n:
            parent[n]=parent[parent[n]]
            n=parent[n]
        return n
    for r,*_ in data:
        a,b=find('s'+r['speaker_id']),find('r'+r['recording_id'])
        parent[max(a,b)]=min(a,b)
    keys=sorted({find('s'+r['speaker_id']) for r,*_ in data})
    index={v:i for i,v in enumerate(keys)}
    return np.array([index[find('s'+r['speaker_id'])] for r,*_ in data])

def distance(x,y,trace=False):
    d=[list(range(len(y)+1))]
    for i,a in enumerate(x,1):
        row=[i]
        for j,b in enumerate(y,1):
            row.append(min(d[-1][j-1]+(a!=b),d[-1][j]+1,row[-1]+1))
        d.append(row)
    if not trace:return d[-1][-1]
    pairs=[]
    i,j=len(x),len(y)
    while i and j:
        if d[i][j]==d[i-1][j-1]+(x[i-1]!=y[j-1]):
            pairs.append((x[i-1],y[j-1]))
            i-=1
            j-=1
        elif d[i][j]==d[i-1][j]+1:i-=1
        else:j-=1
    return pairs

def fit(data,col):
    counts=collections.defaultdict(collections.Counter)
    for row in data:
        for a,b in distance(row[col],row[1],True): counts[a][b]+=1
    lex={}
    for a,c in counts.items():
        b,n=c.most_common(1)[0]
        if n>=3 and 2*n>sum(c.values()) and b!=a:lex[a]=b
    return lex

def measure(data,lex):
    output=[]
    for _,ref,x,y in data:
        mapped=[[m.get(a,a) for a in seq] for seq,m in zip((x,y),lex)]
        output.append([len(ref)]+[distance(ref,z) for z in (x,y,*mapped)])
    return np.array(output)

def summary(data,errors):
    totals=errors.sum(0)
    return dict(clips=len(data),speakers=len({x[0]['speaker_id'] for x in data}),
                recordings=len({x[0]['recording_id'] for x in data}),groups=len(set(cluster(data))),
                hours=sum(float(x[0]['duration_s']) for x in data)/3600,
                words_and_errors=totals.tolist(),rates=(totals[1:]*100/totals[0]).tolist())

def inference(data,errors):
    g=cluster(data)
    sums=np.zeros((g.max()+1,5),dtype='int64')
    np.add.at(sums,g,errors)
    rng=np.random.default_rng(301)
    n=len(sums)
    draw=rng.multinomial(n,[1/n]*n,size=10000)@sums
    signs=2*rng.integers(0,2,size=(100000,n),dtype=np.int8)-1
    out={}
    for a,b in [(1,2),(1,3),(2,4),(3,4),(1,4)]:
        delta=sums[:,a]-sums[:,b]
        p=(1+np.sum(np.abs(signs@delta)>=abs(delta.sum())))/100001
        lo,hi=np.quantile(100*(draw[:,a]-draw[:,b])/draw[:,0],[.025,.975])
        diff=errors[:,a]-errors[:,b]
        out[f'{a}-{b}']=dict(points=100*delta.sum()/sums[:,0].sum(),low=lo,high=hi,
             p=float(p),better_same_worse=[int((diff>0).sum()),int((diff==0).sum()),int((diff<0).sum())])
    return out

def run(root):
    train,dev=[dataset(root,k) for k in ('train','dev')]
    for field in ('clip_id','recording_id','speaker_id','source_reference'):
        assert not {r[field] for r,*_ in train}&{r[field] for r,*_ in dev}
    assert len(train)==4341 and len(dev)==853
    lex=[fit(train,col) for col in (2,3)]
    e=measure(dev,lex)
    report=dict(dev=summary(dev,e),maps=list(map(len,lex)),contrasts=inference(dev,e),folds=[])
    g=cluster(train)
    fold=np.random.default_rng(42).permutation(g.max()+1)[g]%5
    oof=np.zeros((len(train),5),dtype=int)
    for f in range(5):
        a=[x for x,k in zip(train,fold) if k!=f]
        b=[x for x,k in zip(train,fold) if k==f]
        oof[fold==f]=measure(b,[fit(a,col) for col in (2,3)])
        report['folds'].append(summary(b,oof[fold==f]))
    report['pooled']=summary(train,oof)
    return report
if __name__=='__main__':
    print(json.dumps(run(Path(sys.argv[1])),indent=2))
