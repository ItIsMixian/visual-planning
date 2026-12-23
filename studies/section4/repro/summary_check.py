"""Portable check using reported aggregates only. Python 3.9+, no dependencies."""
from math import comb, isclose

def exact(w,l):
    n=w+l
    return min(1., 2*sum(comb(n,j) for j in range(min(w,l)+1))/2**n)

def bounds(n,w,l):
    # Count all ordered paired bootstrap samples by wins and losses.
    mass=[0]*(2*n+1)
    for i in range(n+1):
        for j in range(n-i+1):
            mass[n+i-j]+=comb(n,i)*comb(n-i,j)*w**i*l**j*(n-w-l)**(n-i-j)
    assert sum(mass)==n**n
    def q(p):
        total=0
        for k,m in enumerate(mass):
            total+=m
            if total*1000>=p*n**n:
                return 100*(k-n)/n
    return q(25),q(975)

def verify():
    assert exact(0,0)==1 and exact(3,0)==.25 and exact(0,3)==.25
    assert bounds(3,0,0)==(0.,0.) and bounds(10,10,0)==(100.,100.)
    print("Cube natural: uncovered, missed, selected",20-6,6-3,3)
    assert 3+1-1==3 and 2+1+1+16==20
    print("Cube augmented global vs regional DINOv2, exact p",exact(3,0))
    for model,a,b,w,l in [('DINO-WM',191,213,32,10),('LeWM',166,189,53,30)]:
        assert b-a==w-l
        print("History",model,"net pp",round(100*(w-l)/255,2))
    for n,rows,expected in [
        (100,[(83,94,11,0),(87,89,3,1),(80,80,1,1)],.0029296875),
        (40,[(32,37,5,0),(35,35,1,1),(32,34,2,0)],.1875)]:
        ps=[exact(w,l) for a,b,w,l in rows]
        prev=0
        for rank,i in enumerate(sorted(range(3),key=ps.__getitem__)):
            a,b,w,l=rows[i]
            assert b-a==w-l and l<=a and w<=n-a
            prev=max(prev,min(1.,(3-rank)*ps[i]))
            interval=bounds(n,w,l)
            print(n,["LeWM","DINO-WM","JEPA-WM"][i],"net pp",100*(w-l)/n,
                  "percentiles",interval,"exact",ps[i],"Holm",prev)
            if i==0:
                assert isclose(prev,expected)
                assert interval==((5,17) if n==100 else (2.5,22.5))
if __name__=='__main__':
    verify()
