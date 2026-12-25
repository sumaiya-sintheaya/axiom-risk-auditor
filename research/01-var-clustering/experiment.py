"""Reproduce AXIOM Note 01 using Python 3.9+ and no external data."""
from collections import Counter
from itertools import combinations
from math import log, comb, erfc, sqrt, exp, isclose
from pathlib import Path
import csv

ROOT = Path(__file__).resolve().parent
N, K, P = 500, 5, .01
CASES = {'Separated': (50,150,250,350,450),
         'One pair': (50,150,250,251,450),
         'Clustered': (248,249,250,251,252)}

def ll(a,b,p=None):
    """Bernoulli log likelihood for a zeros and b ones, fitted if p is omitted."""
    if not a+b:
        return 0.0
    if p is None:
        p=b/(a+b)
    return (a*log(1-p) if a else 0.) + (b*log(p) if b else 0.)

def counts(n,k):
    """Number of k-hit paths with each possible number of adjacent pairs."""
    return {k-r:comb(k-1,r-1)*comb(n-k+1,r) for r in range(1,min(k,n-k+1)+1)}

def hits(days,n):
    dates=set(days)
    if len(days)!=len(dates) or not all(1<=i<=n for i in dates):
        raise ValueError('Use distinct days from 1 through n')
    return [int(i in dates) for i in range(1,n+1)]

def analyze(days):
    h=hits(days,N)
    k=sum(h)
    c=Counter(zip(h,h[1:]))
    a,b,d,e=(c[i,j] for i in (0,1) for j in (0,1))
    uc=2*(ll(N-k,k)-ll(N-k,k,P))
    ind=2*(ll(a,b)+ll(d,e)-ll(a+d,b+e))
    dist=counts(N,k)
    exact=sum(v for j,v in dist.items() if j>=e)/comb(N,k)
    return dict(n00=a,n01=b,n10=d,n11=e,LR_uc=uc,p_uc=erfc(sqrt(uc/2)),
                LR_ind=ind,p_ind=erfc(sqrt(ind/2)),LR_cc=uc+ind,
                p_cc=exp(-(uc+ind)/2),p_adjacent=exact)

def verify():
    for n in range(2,13):
        for k in range(1,n):
            observed=Counter(sum(y==x+1 for x,y in zip(path,path[1:]))
                             for path in combinations(range(n),k))
            assert observed==counts(n,k)
    assert sum(counts(N,K).values())==comb(N,K)
    for name,expected in zip(CASES,[(489,5,5,0),(490,4,4,1),(493,1,1,4)]):
        row=analyze(CASES[name])
        assert tuple(row[key] for key in ('n00','n01','n10','n11'))==expected
        assert row['p_uc']==1
    assert isclose(analyze(CASES['Clustered'])['p_adjacent'],496/comb(N,K))
    print('Checks passed.')

if __name__=='__main__':
    verify()
    rows=[dict(case=name,**analyze(days)) for name,days in CASES.items()]
    with (ROOT/'results.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with (ROOT/'paths.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['day',*CASES])
        w.writerows(zip(range(1,N+1),*(hits(days,N) for days in CASES.values())))
    for row in rows:
        print(row)
