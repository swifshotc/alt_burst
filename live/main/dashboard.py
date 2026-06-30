"""Render live_state/dashboard.html for the alt_burst Lighter burst strategy.

Self-contained (stdlib only): reads live_state/positions_live.json (engine state),
model_meta.json, daemon pidfile (liveness) and the tick log (latest equity / tick
summary). Writes a single auto-refreshing HTML file. No exchange connection — it
only reflects what the running daemon has already persisted/logged.

usage: python3 live/main/dashboard.py [--state DIR] [--log FILE] [--pid FILE] [--out FILE]
"""
from __future__ import annotations
import os, sys, re, json, html, glob
from datetime import datetime, timezone

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
STATE = os.path.join(ROOT, "live_state")


def _arg(flag, default):
    return sys.argv[sys.argv.index(flag) + 1] if flag in sys.argv else default


def _read_json(p, default):
    try:
        return json.load(open(p))
    except Exception:
        return default


def _pid_alive(pidfile):
    try:
        pid = int(open(pidfile).read().strip())
        os.kill(pid, 0)
        return pid
    except Exception:
        return None


def _tail(path, n):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace").splitlines()[-n:]
    except Exception:
        return []


def _scan_log(lines):
    """Pull the most recent equity/balance/tick-summary out of the tick log."""
    info = {"balance": None, "equity": None, "last_tick": None,
            "scored": None, "pending": None, "open": None, "entered": None,
            "submit": None}
    for ln in lines:
        m = re.search(r"^\[([0-9T:\-]+Z)\]", ln)
        if m:
            info["last_tick"] = m.group(1)
        m = re.search(r"balance=\$([0-9.]+)", ln)
        if m:
            info["balance"] = float(m.group(1))
        m = re.search(r"equity=\$([0-9.]+)", ln)
        if m:
            info["equity"] = float(m.group(1))
        m = re.search(r"LIVE_SUBMIT=([01])", ln)
        if m:
            info["submit"] = m.group(1)
        m = re.search(r"scored>=thr=(\d+).*pending\D+(\d+).*open=(\d+).*entered_now=(\d+)", ln)
        if m:
            info["scored"], info["pending"], info["open"], info["entered"] = \
                (int(x) for x in m.groups())
    return info


def _fmt(v, pre="$", nd=2):
    return f"{pre}{v:.{nd}f}" if isinstance(v, (int, float)) else "—"


def _rows_open(open_trades):
    if not open_trades:
        return '<tr><td colspan="6" class="muted">no open positions</td></tr>'
    out = []
    for s, t in sorted(open_trades.items()):
        ep = t.get("entry_price", 0.0)
        tp = ep * 1.20
        out.append(
            f"<tr><td>{html.escape(s)}</td><td>{_fmt(t.get('notional'))}</td>"
            f"<td>{ep:.6g}</td><td class='tp'>{tp:.6g}</td>"
            f"<td>{html.escape(str(t.get('entry_ts','—'))[:16])}</td>"
            f"<td>{html.escape(str(t.get('fire_ts','—'))[:16])}</td></tr>")
    return "".join(out)


def _rows_pending(pending):
    if not pending:
        return '<tr><td colspan="4" class="muted">no pending entries</td></tr>'
    out = []
    for s, p in sorted(pending.items()):
        rp = p.get("ref_price", 0.0)
        trig = rp * 1.01
        out.append(
            f"<tr><td>{html.escape(s)}</td><td>{p.get('score',0):.4f}</td>"
            f"<td>{rp:.6g}</td><td class='tp'>&ge; {trig:.6g} (+1%)</td></tr>")
    return "".join(out)


def render(state_dir, log_file, pid_file, out_file):
    st = _read_json(os.path.join(state_dir, "positions_live.json"),
                    {"peak_equity": None, "open_trades": {}, "pending": {}})
    meta = _read_json(os.path.join(state_dir, "model_meta.json"), {})
    n_models = len(glob.glob(os.path.join(state_dir, "model_*.txt")))
    log = _scan_log(_tail(log_file, 400))
    tail = _tail(log_file, 40)
    pid = _pid_alive(pid_file)

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    eq = log["equity"] if log["equity"] is not None else log["balance"]
    peak = st.get("peak_equity")
    dd = (1 - eq / peak) * 100 if (eq and peak) else None
    submit = log["submit"]
    mode = ("LIVE (real orders)" if submit == "1" else
            "PAPER (dry-run)" if submit == "0" else "unknown")
    mode_cls = "live" if submit == "1" else "paper"
    run_cls, run_txt = ("ok", f"RUNNING (pid {pid})") if pid else ("bad", "STOPPED")

    open_n = len(st.get("open_trades", {}))
    pend_n = len(st.get("pending", {}))

    H = f"""<!doctype html><html lang="ja"><head><meta charset="utf-8">
<meta http-equiv="refresh" content="20">
<title>alt_burst live</title>
<style>
:root{{color-scheme:dark}}
body{{font:14px/1.5 ui-monospace,Menlo,Consolas,monospace;background:#0d1117;color:#c9d1d9;margin:0;padding:24px}}
h1{{font-size:18px;margin:0 0 4px}} h2{{font-size:14px;color:#8b949e;margin:24px 0 8px;text-transform:uppercase;letter-spacing:.05em}}
.sub{{color:#8b949e;font-size:12px;margin-bottom:16px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:12px}}
.card{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px 14px}}
.card .k{{color:#8b949e;font-size:11px;text-transform:uppercase}} .card .v{{font-size:20px;margin-top:4px}}
table{{width:100%;border-collapse:collapse;background:#161b22;border:1px solid #30363d;border-radius:8px;overflow:hidden}}
th,td{{text-align:left;padding:7px 10px;border-bottom:1px solid #21262d;font-size:13px}}
th{{color:#8b949e;font-weight:600;font-size:11px;text-transform:uppercase}}
.muted{{color:#6e7681;text-align:center}} .tp{{color:#3fb950}}
.badge{{display:inline-block;padding:2px 9px;border-radius:12px;font-size:12px;font-weight:600}}
.ok{{background:#1a3326;color:#3fb950}} .bad{{background:#3d1d1d;color:#f85149}}
.live{{background:#3d2a14;color:#f0883e}} .paper{{background:#1c2733;color:#58a6ff}}
pre{{background:#161b22;border:1px solid #30363d;border-radius:8px;padding:12px;overflow-x:auto;font-size:12px;color:#8b949e;max-height:320px}}
</style></head><body>
<h1>alt_burst — Lighter burst strategy</h1>
<div class="sub">+20%/48h pump catch · breakout+1% entry · trail+20% exit ·
rendered {now} · auto-refresh 20s</div>

<div class="grid">
  <div class="card"><div class="k">daemon</div><div class="v"><span class="badge {run_cls}">{run_txt}</span></div></div>
  <div class="card"><div class="k">mode</div><div class="v"><span class="badge {mode_cls}">{mode}</span></div></div>
  <div class="card"><div class="k">equity / balance</div><div class="v">{_fmt(eq)}</div></div>
  <div class="card"><div class="k">peak equity</div><div class="v">{_fmt(peak)}</div></div>
  <div class="card"><div class="k">drawdown</div><div class="v">{_fmt(dd, pre='', nd=1)+'%' if dd is not None else '—'}</div></div>
  <div class="card"><div class="k">open / pending</div><div class="v">{open_n} / {pend_n}</div></div>
  <div class="card"><div class="k">last tick (UTC)</div><div class="v" style="font-size:14px">{html.escape(str(log['last_tick'] or '—'))}</div></div>
  <div class="card"><div class="k">model · universe</div><div class="v" style="font-size:14px">{html.escape(str(meta.get('version','—')))} · {len(meta.get('features',[]))}feat</div></div>
</div>

<h2>Open positions ({open_n})</h2>
<table><tr><th>symbol</th><th>notional</th><th>entry px</th><th>TP +20%</th><th>entry (UTC)</th><th>signal (UTC)</th></tr>
{_rows_open(st.get('open_trades', {}))}</table>

<h2>Pending — awaiting breakout confirm ({pend_n})</h2>
<table><tr><th>symbol</th><th>score</th><th>ref px</th><th>trigger</th></tr>
{_rows_pending(st.get('pending', {}))}</table>

<h2>Recent tick log</h2>
<pre>{html.escape(chr(10).join(tail)) or '(no log yet)'}</pre>
</body></html>"""
    os.makedirs(os.path.dirname(out_file), exist_ok=True)
    open(out_file, "w").write(H)
    return out_file


if __name__ == "__main__":
    render(
        _arg("--state", STATE),
        _arg("--log", os.path.join(STATE, "alt_burst.log")),
        _arg("--pid", os.path.join(STATE, "alt_burst.pid")),
        _arg("--out", os.path.join(STATE, "dashboard.html")),
    )
    print(os.path.join(STATE, "dashboard.html"))
