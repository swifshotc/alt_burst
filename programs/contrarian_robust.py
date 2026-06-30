"""Robustness of contrarian long (dip-buy): vs unconditional drift (beta),
per-year persistence, slippage sensitivity. Reconfirm short is dead."""
import os, numpy as np, pandas as pd
from contrarian import load, sim_symbol

def sim_symbol_dated(c, h, l, ts, L, thr, side, sl, tp, maxh):
    n=len(c)
    if n<L+2: return []
    ret=np.empty(n); ret[:]=np.nan; ret[L:]=c[L:]/c[:-L]-1.0
    out=[]; i=L
    while i<n-1:
        r=ret[i]
        if not np.isfinite(r): i+=1; continue
        d=0
        if side in('long','both') and r<=-thr: d=1
        elif side in('short','both') and r>=thr: d=-1
        if d==0: i+=1; continue
        entry=c[i]
        if d==1: tp_px,sl_px=entry*(1+tp),entry*(1-sl)
        else: tp_px,sl_px=entry*(1-tp),entry*(1+sl)
        end=min(i+maxh,n-1); outr=None; hold=end-i
        for j in range(i+1,end+1):
            hi,lo=h[j],l[j]
            if d==1: hit_sl,hit_tp=lo<=sl_px,hi>=tp_px
            else: hit_sl,hit_tp=hi>=sl_px,lo<=tp_px
            if hit_sl: outr=-sl; hold=j-i; break
            if hit_tp: outr=tp; hold=j-i; break
        if outr is None: outr=d*(c[end]/entry-1.0)
        yr=pd.Timestamp(ts[i]).year
        out.append((outr,hold,yr)); i=i+hold+1
    return out

def collect(data, L, thr, side, sl, tp, maxh):
    rows=[]
    for sym,(c,h,l,ts) in data.items():
        for r in sim_symbol_dated(c,h,l,ts,L,thr,side,sl,tp,maxh):
            rows.append((sym,)+r)
    return pd.DataFrame(rows,columns=['sym','ret','hold','year'])

def baseline_drift(data, maxh):
    """Unconditional forward maxh-bar return (beta benchmark) + 48h fwd."""
    rs=[]
    for sym,(c,h,l,ts) in data.items():
        n=len(c)
        if n<maxh+1: continue
        fr=c[maxh:]/c[:-maxh]-1.0
        rs.append(fr)
    allr=np.concatenate(rs)
    return allr.mean(), np.median(allr)

if __name__=='__main__':
    data=load(); print(f'loaded {len(data)}',flush=True)
    bm,bmed=baseline_drift(data,48)
    print(f'\nBASELINE unconditional 48h fwd return: mean {bm*100:.2f}% median {bmed*100:.2f}%')
    # candidate robust long configs (favor wider TP = fewer round-trips, cost-robust)
    cfgs=[('long',24,0.20,0.15,0.20),('long',24,0.15,0.15,0.20),
          ('long',12,0.15,0.15,0.20),('long',6,0.15,0.15,0.20),
          ('long',24,0.20,0.15,0.10),('long',12,0.20,0.15,0.10),
          ('short',24,0.20,0.15,0.20),('short',12,0.10,0.15,0.20)]
    for side,L,thr,sl,tp in cfgs:
        df=collect(data,L,thr,side,sl,tp,48)
        if len(df)==0: continue
        m=df['ret'].mean(); win=(df['ret']>0).mean()
        # per-year
        yr=df.groupby('year')['ret'].agg(['count','mean'])
        yr['mean']=(yr['mean']*100).round(2)
        ys=' '.join(f"{int(y)}:{r['mean']:+.1f}%(n{int(r['count'])})" for y,r in yr.iterrows())
        # slippage sensitivity: round-trip cost subtracted per trade
        line=f"\n{side} L{L} thr{thr} sl{sl} tp{tp}: n{len(df)} win{win*100:.0f}% mean{m*100:+.2f}% hold{df['hold'].mean():.0f}h"
        print(line)
        for rt in (0.0,0.002,0.005,0.01):
            net=(df['ret']-rt)
            ce=net.mean()/df['hold'].mean()*24*365
            print(f"   rt{rt*100:.1f}%: net/trade {net.mean()*100:+.2f}% total {net.sum():.1f} capEff {ce:.2f}")
        print('   peryr',ys)
