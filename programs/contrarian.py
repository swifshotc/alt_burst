"""Contrarian (mean-reversion) + stop-loss sweep, event-level expectancy.

Idea: current strategy is trend-following (breakout long). User suspects entries
reverse a lot. Test whether FADING extreme moves (short spikes / buy dips) with a
stop-loss is profitable.

Event-level: at each signal bar enter at close; scan forward up to maxh bars;
resolve TP/SL intrabar via high/low (SL-first if both hit same bar = pessimistic);
else exit at timeout close. Per-symbol cooldown (no new entry while one open).
capEff = mean_ret / mean_hold_h * 24 * 365  (annualized per-slot return, gross).
Lighter fees ~0; gross first, slippage sensitivity separate.
"""
import sys, glob, os
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), '..', 'data', 'klines_1h')

def load():
    out = {}
    for f in glob.glob(os.path.join(DATA, '*.pkl.gz')):
        sym = os.path.basename(f)[:-7]
        df = pd.read_pickle(f)
        out[sym] = (df['close'].to_numpy(float), df['high'].to_numpy(float),
                    df['low'].to_numpy(float), df['ts'].to_numpy())
    return out

def sim_symbol(c, h, l, L, thr, side, sl, tp, maxh):
    """side: 'long' (buy dips), 'short' (fade spikes), 'both'. Returns list of (ret, hold)."""
    n = len(c)
    if n < L + 2:
        return []
    ret = np.empty(n); ret[:] = np.nan
    ret[L:] = c[L:] / c[:-L] - 1.0
    trades = []
    i = L
    while i < n - 1:
        r = ret[i]
        if not np.isfinite(r):
            i += 1; continue
        d = 0
        if (side in ('long', 'both')) and r <= -thr:
            d = +1
        elif (side in ('short', 'both')) and r >= thr:
            d = -1
        if d == 0:
            i += 1; continue
        entry = c[i]
        if d == +1:
            tp_px, sl_px = entry * (1 + tp), entry * (1 - sl)
        else:
            tp_px, sl_px = entry * (1 - tp), entry * (1 + sl)
        end = min(i + maxh, n - 1)
        outr = None; hold = end - i
        for j in range(i + 1, end + 1):
            hi, lo = h[j], l[j]
            if d == +1:
                hit_sl = lo <= sl_px
                hit_tp = hi >= tp_px
            else:
                hit_sl = hi >= sl_px
                hit_tp = lo <= tp_px
            if hit_sl:                       # SL-first pessimistic
                outr = -sl; hold = j - i; break
            if hit_tp:
                outr = +tp; hold = j - i; break
        if outr is None:
            outr = d * (c[end] / entry - 1.0)
        trades.append((outr, hold))
        i = i + hold + 1                     # cooldown: no overlap on same sym
    return trades

def run(data, L, thr, side, sl, tp, maxh):
    allr = []
    for sym, (c, h, l, ts) in data.items():
        allr.extend(sim_symbol(c, h, l, L, thr, side, sl, tp, maxh))
    if not allr:
        return None
    r = np.array([x[0] for x in allr]); hold = np.array([x[1] for x in allr])
    mean = r.mean(); mh = hold.mean()
    capEff = mean / mh * 24 * 365 if mh > 0 else 0
    return dict(n=len(r), win=(r > 0).mean(), mean=mean, med=np.median(r),
                hold=mh, total=r.sum(), capEff=capEff)

if __name__ == '__main__':
    data = load()
    print(f'loaded {len(data)} syms', flush=True)
    # sweep
    Ls = [int(x) for x in os.environ.get('LS', '6,12,24').split(',')]
    thrs = [float(x) for x in os.environ.get('THRS', '0.05,0.10,0.15,0.20').split(',')]
    sls = [float(x) for x in os.environ.get('SLS', '0.05,0.10,0.15').split(',')]
    tps = [float(x) for x in os.environ.get('TPS', '0.05,0.10,0.20').split(',')]
    sides = os.environ.get('SIDES', 'long,short').split(',')
    maxh = int(os.environ.get('MAXH', '48'))
    rows = []
    for side in sides:
        for L in Ls:
            for thr in thrs:
                for sl in sls:
                    for tp in tps:
                        m = run(data, L, thr, side, sl, tp, maxh)
                        if m and m['n'] >= 50:
                            rows.append(dict(side=side, L=L, thr=thr, sl=sl, tp=tp, **m))
    df = pd.DataFrame(rows)
    pd.set_option('display.width', 200, 'display.max_columns', 30)
    df['capEff'] = df['capEff'].round(3); df['mean'] = (df['mean']*100).round(2)
    df['med'] = (df['med']*100).round(2); df['win'] = (df['win']*100).round(1)
    df['hold'] = df['hold'].round(1); df['total'] = df['total'].round(1)
    print('TOP by total return:'); print(df.sort_values('total', ascending=False).head(20).to_string(index=False))
    print('\nTOP by capEff (n>=200):'); print(df[df.n>=200].sort_values('capEff', ascending=False).head(20).to_string(index=False))
    print('\nBOTTOM by total:'); print(df.sort_values('total').head(8).to_string(index=False))
    df.to_pickle(os.path.join(os.path.dirname(__file__), '..', 'data', 'contrarian_sweep.pkl.gz'))
