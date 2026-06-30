"""Integrated portfolio backtest with bar-level MTM, concurrency, graduated
DD-throttle, and per-symbol slippage. Compares three strategies on ONE engine,
same capital/params:
  current    = model-selected pump candidates (trades_H48_q*) long, TP20%, 48h timestop, no SL
  contrarian = 24h<=-20% dip -> long, TP10%, SL15%, 48h timestop
  combo      = both signal streams sharing capital/slots
Equity in x-units (start 1.0); slippage uses AUM_USD to turn weight into notional.
usage: portfolio_bt.py [mode]  mode in current|contrarian|combo|all
env: GRAD_CAP W_MAX MAX_GROSS AUM_USD SLIP_K HALFSPREAD TOPQ
"""
import os, sys, glob
import numpy as np, pandas as pd

DATA = os.path.join(os.path.dirname(__file__), '..', 'data')
GRAD_CAP = float(os.environ.get('GRAD_CAP', 0.15))
W_MAX = float(os.environ.get('W_MAX', 0.06))
MAX_GROSS = float(os.environ.get('MAX_GROSS', 0.6))
AUM_USD = float(os.environ.get('AUM_USD', 50000))
SLIP_K = float(os.environ.get('SLIP_K', 0.03))     # sqrt-impact coeff (memory: 0.10 overstates ~10x)
HALFSPREAD = float(os.environ.get('HALFSPREAD', 0.0005))
TOPQ = os.environ.get('TOPQ', '0.99')

def load_px():
    PX = {}
    for f in glob.glob(os.path.join(DATA, 'klines_1h', '*.pkl.gz')):
        s = os.path.basename(f)[:-7]
        df = pd.read_pickle(f)
        ts = pd.to_datetime(df['ts'].values, utc=True)
        PX[s] = dict(h=df['high'].to_numpy(float), l=df['low'].to_numpy(float),
                     c=df['close'].to_numpy(float), idx={t: i for i, t in enumerate(ts)},
                     ts=ts)
    return PX

def adv_map():
    a = pd.read_pickle(os.path.join(DATA, 'adv.pkl.gz'))
    d = dict(zip(a['sym'], a['adv_hr']))
    med = float(a['adv_hr'].median())
    return d, med

def sig_current(PX):
    tr = pd.read_pickle(os.path.join(DATA, f'trades_H48_q{TOPQ}.pkl.gz'))
    out = []
    for _, r in tr.iterrows():
        out.append((pd.Timestamp(r['ts']).tz_convert('UTC') if pd.Timestamp(r['ts']).tzinfo
                    else pd.Timestamp(r['ts'], tz='UTC'), r['sym'], 0.20, 0.0, 48, 'cur'))
    return out

def sig_contrarian(PX, L=24, thr=0.20, tp=0.10, sl=0.15, maxh=48, liq_min=0.0, ADV=None, advmed=0.0):
    out = []
    for s, d in PX.items():
        if liq_min > 0 and (ADV.get(s, advmed) < liq_min): continue
        c = d['c']; n = len(c)
        if n < L + 2: continue
        ret = np.empty(n); ret[:] = np.nan; ret[L:] = c[L:] / c[:-L] - 1.0
        for i in np.where(ret <= -thr)[0]:
            if i >= n - 1: continue
            out.append((d['ts'][i], s, tp, sl, maxh, 'con'))
    return out

def regime_series(PX, timeline):
    """Causal pumpiness index: fraction of coins whose REALIZED trailing-48h max
    gain >= 20% (uses only past bars). Smoothed 14d; 'pumpy' if above its trailing
    180d median. Returns hour->pump_mult_for_current in [0,1] (contrarian = 1-x via caller)."""
    # hourly universe pump rate
    rates = None; cnt = None
    for s, d in PX.items():
        c = d['c']; h = d['h']; n = len(c)
        if n < 50: continue
        rmax = pd.Series(h).rolling(48).max().to_numpy()
        base = np.concatenate([np.full(48, np.nan), c[:-48]])
        flag = (rmax / base - 1.0 >= 0.20).astype(float)
        flag[~np.isfinite(rmax / base)] = np.nan
        ser = pd.Series(flag, index=d['ts'])
        ser = ser[~ser.index.duplicated()]
        if rates is None:
            rates = ser.fillna(0); cnt = ser.notna().astype(float)
        else:
            rates = rates.add(ser.fillna(0), fill_value=0)
            cnt = cnt.add(ser.notna().astype(float), fill_value=0)
    rate = (rates / cnt.replace(0, np.nan)).reindex(timeline).ffill()
    sm = rate.rolling(24 * 14, min_periods=24).mean()
    med = sm.rolling(24 * 180, min_periods=24 * 30).median()
    # soft regime in [0,1]: 1 when well above median (pumpy), 0 when below
    z = (sm - med) / (sm.rolling(24 * 180, min_periods=24 * 30).std() + 1e-9)
    mult = (0.5 + 0.5 * np.tanh(z)).clip(0, 1)   # ~0.5 neutral early, ->1 pumpy, ->0 calm
    return mult.fillna(0.5)


def run(PX, ADV, advmed, signals, label, regime=None, tilt=0.0, exp_floor=None):
    # bucket signals by hour
    by_ts = {}
    for ts, s, tp, sl, mh, tag in signals:
        by_ts.setdefault(ts, []).append((s, tp, sl, mh, tag))
    tss = [ts for ts, *_ in signals]
    t0, t1 = min(tss), max(tss) + pd.Timedelta(hours=50)
    timeline = pd.date_range(t0, t1, freq='1h')
    eq = cash = peak = 1.0
    open_pos = []; open_syms = set()
    ec = np.empty(len(timeline)); ddc = np.empty(len(timeline))
    taken = skipped = 0

    def slip(s, commit_frac):
        notional = commit_frac * eq * AUM_USD
        adv = ADV.get(s, advmed)
        return HALFSPREAD + SLIP_K * np.sqrt(max(notional, 1.0) / max(adv, 1.0))

    for bi, t in enumerate(timeline):
        # close/exit
        still = []
        for ps in open_pos:
            d = PX[ps['sym']]; idx = d['idx'].get(t)
            if idx is None:
                still.append(ps); continue
            hi, lo, cl = d['h'][idx], d['l'][idx], d['c'][idx]
            ex = None
            if ps['sl'] > 0 and lo <= ps['entry'] * (1 - ps['sl']):
                ex = ps['entry'] * (1 - ps['sl'])          # SL-first pessimistic
            elif hi >= ps['entry'] * (1 + ps['tp']):
                ex = ps['entry'] * (1 + ps['tp'])
            elif t >= ps['deadline']:
                ex = cl
            if ex is not None:
                sc = slip(ps['sym'], ps['committed'])
                net = ex / ps['entry'] - 1 - sc            # exit slippage (entry slip already paid)
                cash += ps['committed'] * (1 + net)
                open_syms.discard(ps['sym'])
            else:
                still.append(ps)
        open_pos = still
        # MTM
        mtm = 0.0
        for ps in open_pos:
            d = PX[ps['sym']]; idx = d['idx'].get(t)
            cl = d['c'][idx] if idx is not None else ps['entry']
            mtm += ps['committed'] * (cl / ps['entry'])
        eq = cash + mtm; peak = max(peak, eq); dd = 1 - eq / peak
        ec[bi] = eq; ddc[bi] = dd
        # open
        rg = float(regime.get(t, 0.5)) if regime is not None else 0.5
        for s, tp, sl, mh, tag in by_ts.get(t, []):
            if s in open_syms: continue
            d = PX[s]; idx = d['idx'].get(t)
            if idx is None or idx >= len(d['c']) - 1: continue
            tm = 1.0
            if tilt > 0:
                tm = (1 - tilt) + tilt * (rg if tag == 'cur' else (1 - rg))
            if exp_floor is not None:                  # regime total-exposure scaling
                tm *= exp_floor + (1 - exp_floor) * rg
            w = W_MAX * tm * (max(0.0, 1 - dd / GRAD_CAP) if GRAD_CAP > 0 else 1.0)
            commit = min(w * eq, cash)
            og = sum(q['committed'] for q in open_pos)
            if commit <= 1e-6 or og + commit > MAX_GROSS * eq + 1e-9:
                skipped += 1; continue
            sc = slip(s, commit)
            entry = d['c'][idx] * (1 + sc)                 # entry slippage baked into basis
            open_pos.append(dict(sym=s, entry=entry, tp=tp, sl=sl,
                                 deadline=t + pd.Timedelta(hours=mh), committed=commit))
            open_syms.add(s); cash -= commit; taken += 1
    maxdd = ddc.max()
    yrs = (timeline[-1] - timeline[0]).total_seconds() / 3600 / 24 / 365
    cagr = eq ** (1 / yrs) - 1
    ann = pd.Series(ec, index=timeline)
    yr = ann.resample('YE').last().pct_change().dropna()
    ys = ' '.join(f"{k.year}:{v*100:+.0f}%" for k, v in yr.items())
    wi = int(np.argmax(ddc))
    print(f"\n[{label}] final={eq:.2f}x CAGR={cagr*100:+.1f}% trueDD={maxdd*100:.1f}% "
          f"Calmar={cagr/max(maxdd,1e-9):.2f} taken={taken} skip={skipped}")
    print(f"   deepestDD {maxdd*100:.1f}% @ {timeline[wi].date()}  yearEnd: {ys}")
    return ann

if __name__ == '__main__':
    mode = (sys.argv[1] if len(sys.argv) > 1 else 'all')
    PX = load_px(); ADV, advmed = adv_map()
    print(f"loaded {len(PX)} syms; GRAD_CAP={GRAD_CAP} W_MAX={W_MAX} MAX_GROSS={MAX_GROSS} "
          f"AUM=${AUM_USD:.0f} SLIP_K={SLIP_K}")
    LIQ_MIN = float(os.environ.get('LIQ_MIN', 300000))
    cur = sig_current(PX); con = sig_contrarian(PX)
    conL = sig_contrarian(PX, liq_min=LIQ_MIN, ADV=ADV, advmed=advmed)
    print(f"signals: current={len(cur)} contrarian={len(con)} contrarian_liquid(>{LIQ_MIN:.0f})={len(conL)}")
    if mode in ('current', 'all'): run(PX, ADV, advmed, cur, 'current')
    if mode in ('contrarian', 'all'): run(PX, ADV, advmed, con, 'contrarian')
    if mode in ('contrarian_liq', 'all'): run(PX, ADV, advmed, conL, 'contrarian_liquid')
    if mode in ('combo', 'all'): run(PX, ADV, advmed, cur + con, 'combo(all-dip)')
    if mode in ('combo_liq', 'all'): run(PX, ADV, advmed, cur + conL, 'combo(liquid-dip)')
    if mode in ('dynamic', 'all'):
        allsig = cur + conL
        tl = pd.date_range(min(x[0] for x in allsig),
                           max(x[0] for x in allsig) + pd.Timedelta(hours=50), freq='1h')
        rg = regime_series(PX, tl)
        print(f"   regime pumpy-frac(mult>0.6)={float((rg>0.6).mean()):.2f} calm-frac(<0.4)={float((rg<0.4).mean()):.2f}")
        for tilt in (float(x) for x in os.environ.get('TILTS', '0.5,0.8,1.0').split(',')):
            run(PX, ADV, advmed, allsig, f'dynamic tilt={tilt}', regime=rg, tilt=tilt)
    if mode in ('regime_exposure', 'all'):
        tl = pd.date_range(min(x[0] for x in cur),
                           max(x[0] for x in cur) + pd.Timedelta(hours=50), freq='1h')
        rg = regime_series(PX, tl)
        run(PX, ADV, advmed, cur, 'current (baseline)')
        for fl in (float(x) for x in os.environ.get('FLOORS', '0.5,0.3,0.1').split(',')):
            run(PX, ADV, advmed, cur, f'current+regime-exposure floor={fl}', regime=rg, exp_floor=fl)
