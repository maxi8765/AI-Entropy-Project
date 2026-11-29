#!/usr/bin/env python3
"""Virtual Qubit feasibility harness (OpenRouter).

Stage 1 tools: find models and providers that expose temperature, logprobs and
logit_bias; probe numerical precision and bias behaviour; collect repeated
identical calls; analyse signed logprob differences for discrete clusters.

Standard library only. Set OPENROUTER_API_KEY. See README.md for usage.
"""
import argparse
import hashlib
import json
import math
import os
import sqlite3
import struct
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal

BASE = os.environ.get("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1").rstrip("/")
DEFAULT_PROMPT = "Reply with exactly one character: 0 or 1."
NEEDED = ["temperature", "logprobs", "top_logprobs", "logit_bias"]


# ---------------------------------------------------------------- HTTP

def http(method, path, body=None, timeout=120):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(BASE + path, data=data, method=method)
    req.add_header("Content-Type", "application/json")
    key = os.environ.get("OPENROUTER_API_KEY")
    if key:
        req.add_header("Authorization", "Bearer " + key)
    req.add_header("X-Title", "virtual-qubit")
    t0 = time.perf_counter()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, status = r.read().decode(), r.status
    except urllib.error.HTTPError as e:
        raw, status = e.read().decode(errors="replace"), e.code
    except Exception as e:  # network failure
        raw, status = json.dumps({"error": {"message": repr(e)}}), 0
    return status, raw, time.perf_counter() - t0


def jloads(raw):
    # Decimal keeps the exact digits the API sent, so equality tests are bitwise on the text.
    return json.loads(raw, parse_float=Decimal)


def dec(x):
    return None if x is None else Decimal(str(x))


# ---------------------------------------------------------------- request / response

def build_body(a, bias=None):
    msgs = []
    if a.system:
        msgs.append({"role": "system", "content": a.system})
    msgs.append({"role": "user", "content": a.prompt})
    prov = {"require_parameters": True, "allow_fallbacks": False}
    if a.provider:
        prov["only"] = [a.provider]
    body = {
        "model": a.model,
        "messages": msgs,
        "temperature": 0,
        "top_p": 1,
        "max_tokens": 1,
        "logprobs": True,
        "top_logprobs": 20,
        "provider": prov,
    }
    if a.seed is not None:
        body["seed"] = a.seed
    if bias:
        body["logit_bias"] = {str(k): v for k, v in bias.items()}
    return body


def parse(raw, tok_a, tok_b):
    r = {"out": None, "out_lp": None, "lp_a": None, "lp_b": None, "diff": None,
         "tops": None, "provider": None, "model": None, "fingerprint": None,
         "gen_id": None, "error": None}
    try:
        j = jloads(raw)
    except ValueError:
        r["error"] = "bad json: " + raw[:200]
        return r
    if "error" in j:
        r["error"] = json.dumps(j["error"], default=str)[:500]
        return r
    r["provider"], r["model"] = j.get("provider"), j.get("model")
    r["fingerprint"], r["gen_id"] = j.get("system_fingerprint"), j.get("id")
    try:
        ch = j["choices"][0]
    except (KeyError, IndexError):
        r["error"] = "no choices"
        return r
    content = ((ch.get("logprobs") or {}).get("content")) or []
    if not content:
        r["out"] = (ch.get("message") or {}).get("content")
        r["error"] = "no logprobs returned"
        return r
    first = content[0]
    r["out"], r["out_lp"] = first.get("token"), dec(first.get("logprob"))
    tops = first.get("top_logprobs") or []
    r["tops"] = [(t.get("token"), str(dec(t.get("logprob")))) for t in tops]
    for t in tops:
        if t.get("token") == tok_a and r["lp_a"] is None:
            r["lp_a"] = dec(t.get("logprob"))
        if t.get("token") == tok_b and r["lp_b"] is None:
            r["lp_b"] = dec(t.get("logprob"))
    if r["lp_a"] is not None and r["lp_b"] is not None:
        r["diff"] = r["lp_a"] - r["lp_b"]  # signed: >0 favours token A
    return r


def call(a, bias=None):
    st, raw, lat = http("POST", "/chat/completions", build_body(a, bias))
    r = parse(raw, a.tok_a, a.tok_b)
    r["status"], r["latency"], r["ts"] = st, lat, time.time()
    return r


# ---------------------------------------------------------------- numerics

def sig_digits(d):
    if d is None or d == 0:
        return 0
    return len(d.normalize().as_tuple().digits)


def ulp32(x):
    x = abs(float(x))
    if x == 0:
        return 2.0 ** -149
    return 2.0 ** (math.floor(math.log2(x)) - 23)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def is_f32_text(d):
    """True if the value is exactly a float32 number, or is the shortest text of one."""
    f = float(d)
    if f32(f) == f:
        return True
    n = sig_digits(d)
    return n <= 9 and float(f"{f32(f):.{max(n, 1)}g}") == f


# ---------------------------------------------------------------- commands

def cmd_models(a):
    if a.endpoints:
        st, raw, _ = http("GET", f"/models/{a.endpoints}/endpoints")
        if st != 200:
            sys.exit(f"HTTP {st}: {raw[:300]}")
        eps = (jloads(raw).get("data") or {}).get("endpoints") or []
        print(f"{'provider_name':22} {'tag/slug':28} {'quant':8} {'in$/M':>8} {'out$/M':>8}  missing")
        for e in eps:
            sp = set(e.get("supported_parameters") or [])
            miss = [p for p in NEEDED if p not in sp]
            pr = e.get("pricing") or {}
            slug = e.get("tag") or e.get("slug") or ""
            print(f"{str(e.get('provider_name')):22} {str(slug):28} {str(e.get('quantization')):8} "
                  f"{float(pr.get('prompt', 0)) * 1e6:8.3f} {float(pr.get('completion', 0)) * 1e6:8.3f}  "
                  f"{','.join(miss) or '-'}")
        return
    st, raw, _ = http("GET", "/models?supported_parameters=" + ",".join(NEEDED))
    if st != 200:
        sys.exit(f"HTTP {st}: {raw[:300]}")
    rows = []
    for m in jloads(raw).get("data", []):
        sp = set(m.get("supported_parameters") or [])
        if not all(p in sp for p in NEEDED):
            continue
        pr = m.get("pricing") or {}
        cost = float(pr.get("prompt", 0)) + float(pr.get("completion", 0))
        rows.append((cost, m["id"], float(pr.get("prompt", 0)) * 1e6, float(pr.get("completion", 0)) * 1e6))
    rows.sort()
    print(f"{'model':60} {'in$/M':>8} {'out$/M':>8}")
    for _, mid, pi, po in rows[: a.limit]:
        print(f"{mid:60} {pi:8.3f} {po:8.3f}")
    print(f"\n{len(rows)} models list all of: {', '.join(NEEDED)}. "
          "Support varies by provider: check with --endpoints MODEL.")


def show(label, r, a):
    if r["error"]:
        print(f"  {label}: status {r['status']} ERROR {r['error']}")
        return
    print(f"  {label}: out={r['out']!r} {a.tok_a}={r['lp_a']} {a.tok_b}={r['lp_b']} "
          f"diff={r['diff']} provider={r['provider']} lat={r['latency']:.2f}s")


def cmd_probe(a):
    print(f"Model {a.model}  provider {a.provider or '(any, fallbacks off)'}")
    print(f"Prompt {a.prompt!r}  tokens A={a.tok_a!r} B={a.tok_b!r}\n")

    print("1. Baseline (no bias)")
    base = [call(a) for _ in range(a.repeats)]
    for i, r in enumerate(base):
        show(f"#{i}", r, a)
    ok = [r for r in base if not r["error"]]
    if not ok:
        sys.exit("\nNo usable responses. Check model, provider slug and key.")
    r0 = ok[0]
    print(f"  top_logprobs returned: {len(r0['tops'] or [])}")
    print(f"  top tokens: {[t for t, _ in (r0['tops'] or [])[:8]]}")
    if r0["lp_a"] is None or r0["lp_b"] is None:
        print("  WARNING: A or B missing from top_logprobs. Adjust prompt or tokens (check leading spaces).")
    vals = [r["lp_a"] for r in ok if r["lp_a"] is not None]
    if vals:
        print(f"  significant digits in logprobs: {sorted(Counter(sig_digits(v) for v in vals).items())}")
        print(f"  looks float32-rounded: {all(is_f32_text(v) for v in vals)}")
        print(f"  float32 ulp at |lp_A|: {ulp32(vals[0]):.3g}")
    diffs = [r["diff"] for r in ok if r["diff"] is not None]
    print(f"  distinct exact diffs across {len(diffs)} calls: {len(set(diffs))}")
    print(f"  distinct output tokens: {dict(Counter(r['out'] for r in ok))}")
    # most common baseline value, so cluster jitter doesn't masquerade as bias effect
    base_diff = Counter(diffs).most_common(1)[0][0] if diffs else None

    if a.id_a is None or a.id_b is None:
        print("\nSkipping bias tests: pass --id-a and --id-b (token IDs in this model's tokenizer).")
        return

    base_out = Counter(r["out"] for r in ok).most_common(1)[0][0]
    base_set = set(diffs)
    print(f"  baseline clusters seen: {sorted(base_set)}")

    print("\n2. Token ID check (ban the winner with -100, or force the loser with +100)")
    for tid, tok in ((a.id_a, a.tok_a), (a.id_b, a.tok_b)):
        b = -100 if base_out == tok else 100
        r = call(a, {tid: b})
        show(f"bias {tid}={b}", r, a)
        if not r["error"]:
            ok_id = (r["out"] != tok) if b < 0 else (r["out"] == tok)
            print(f"    ID {tid} -> {tok!r}: {'CONFIRMED' if ok_id else 'NOT confirmed (bias ignored or wrong ID)'}")

    if not base_set:
        print("\nSkipping bias tests: baseline diff unavailable.")
        return

    print("\n3. Are returned logprobs pre- or post-bias?")
    # A post-bias report would shift the gap by about +20; cluster jitter is far smaller.
    r = call(a, {a.id_a: 20})
    if r["diff"] is not None:
        ref = sorted(base_set)[len(base_set) // 2]
        pre = abs(float(r["diff"] - ref)) < 10
        print(f"  bias +20 on A: diff {r['diff']} vs baseline {ref} -> "
              f"{'PRE-bias (diff not shifted)' if pre else 'POST-bias (diff shifted)'}")
    else:
        pre = True
        print("  diff unavailable; assuming pre-bias")

    print("\n4. Fractional bias: does the output follow effective gap = diff + bias?")
    print("  (pre-bias only; each bias puts the decision boundary at gap = -bias)")
    print(f"  {'bias on A':>10} {'diff':>20} {'eff gap':>10} {'predicted':>9} {'out':>5}  match")
    hits = tot = 0
    for b in a.bias_steps:
        r = call(a, {a.id_a: b})
        if r["error"] or r["diff"] is None:
            print(f"  {b:>10}  {r['error'] or 'diff unavailable'}")
            continue
        eff = float(r["diff"]) + (b if pre else 0)
        pred = a.tok_a if eff > 0 else a.tok_b
        m = r["out"] == pred
        hits += m
        tot += 1
        print(f"  {b:>10} {str(r['diff']):>20} {eff:>10.4f} {pred!r:>9} {r['out']!r:>5}  {'yes' if m else 'NO'}")
    print(f"  {hits}/{tot} match. All matching means fractional bias works.")
    print("  If mismatches fit the bias truncated toward zero (or rounded) to an integer,")
    print("  only whole-number bias is applied. eff gap = 0 is a tie; note which token wins it.")


def db_open(path):
    con = sqlite3.connect(path, check_same_thread=False)
    con.execute("""CREATE TABLE IF NOT EXISTS calls(
        id INTEGER PRIMARY KEY, run TEXT, ts REAL, latency REAL, status INTEGER,
        model_req TEXT, model TEXT, provider_req TEXT, provider TEXT, fingerprint TEXT,
        gen_id TEXT, prompt_sha TEXT, bias TEXT, bias_a REAL, bias_b REAL, concurrency INTEGER, wave INTEGER,
        tok_a TEXT, tok_b TEXT, out TEXT, out_lp TEXT, lp_a TEXT, lp_b TEXT,
        diff TEXT, tops TEXT, error TEXT)""")
    have = {r[1] for r in con.execute("PRAGMA table_info(calls)")}
    for col in ("bias_a", "bias_b"):  # migrate databases made by the first version
        if col not in have:
            con.execute(f"ALTER TABLE calls ADD COLUMN {col} REAL")
    return con


def cmd_collect(a):
    con = db_open(a.db)
    lock = threading.Lock()
    bias = {}
    if a.bias_a:
        if a.id_a is None: sys.exit("--bias-a needs --id-a")
        bias[a.id_a] = a.bias_a
    if a.bias_b:
        if a.id_b is None: sys.exit("--bias-b needs --id-b")
        bias[a.id_b] = a.bias_b
    bias = bias or None
    sha = hashlib.sha256((a.system or "").encode() + b"\0" + a.prompt.encode()).hexdigest()[:16]
    run = a.run or time.strftime("run-%Y%m%d-%H%M%S")
    s = lambda x: None if x is None else str(x)
    done = errs = 0

    def one(wave):
        r = call(a, bias)
        with lock:
            con.execute("INSERT INTO calls(run,ts,latency,status,model_req,model,provider_req,provider,"
                        "fingerprint,gen_id,prompt_sha,bias,bias_a,bias_b,concurrency,wave,tok_a,tok_b,out,out_lp,"
                        "lp_a,lp_b,diff,tops,error) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                        (run, r["ts"], r["latency"], r["status"], a.model, s(r["model"]), a.provider,
                         s(r["provider"]), s(r["fingerprint"]), s(r["gen_id"]), sha, json.dumps(bias), a.bias_a, a.bias_b,
                         a.concurrency, wave, a.tok_a, a.tok_b, r["out"], s(r["out_lp"]), s(r["lp_a"]),
                         s(r["lp_b"]), s(r["diff"]), json.dumps(r["tops"]), r["error"]))
        return r

    print(f"run {run}: {a.n} calls, concurrency {a.concurrency}, db {a.db}")
    waves = math.ceil(a.n / a.concurrency)
    with ThreadPoolExecutor(max_workers=a.concurrency) as ex:
        for w in range(waves):
            k = min(a.concurrency, a.n - w * a.concurrency)
            for r in ex.map(one, [w] * k):  # whole wave fires together
                done += 1
                errs += bool(r["error"])
            con.commit()
            if (w + 1) % max(1, waves // 20) == 0 or w == waves - 1:
                print(f"  {done}/{a.n} done, {errs} errors")
            if errs > max(10, done // 2):
                con.commit()
                sys.exit("Too many errors, stopping. Inspect with: analyse --errors")
            if a.interval:
                time.sleep(a.interval)
    con.commit()


def mcv_min_entropy(counts, n):
    """NIST SP 800-90B 6.3.1 most-common-value estimate with 99% upper bound on p."""
    if n < 2:
        return None, None
    p = max(counts) / n
    pu = min(1.0, p + 2.576 * math.sqrt(p * (1 - p) / (n - 1)))
    return p, -math.log2(pu)


def cmd_analyse(a):
    con = db_open(a.db)
    where, params = [], []
    if a.run:
        where.append("run=?"); params.append(a.run)
    if a.fingerprint:
        where.append("fingerprint=?"); params.append(a.fingerprint)
    q = "SELECT * FROM calls" + (" WHERE " + " AND ".join(where) if where else "") + " ORDER BY ts"
    cur = con.execute(q, params)
    cols = [c[0] for c in cur.description]
    rows = [dict(zip(cols, r)) for r in cur]
    if not rows:
        sys.exit("No rows.")
    good = [r for r in rows if not r["error"]]
    print(f"rows {len(rows)}  usable {len(good)}  errors {len(rows) - len(good)}")
    if a.errors:
        for e, c in Counter(r["error"] for r in rows if r["error"]).most_common(10):
            print(f"  {c:6}  {e}")
    if not good:
        return
    ta, tb = good[0]["tok_a"], good[0]["tok_b"]
    print(f"runs {dict(Counter(r['run'] for r in good))}")
    print(f"providers {dict(Counter(r['provider'] for r in good))}")
    print(f"models served {dict(Counter(r['model'] for r in good))}")
    print(f"fingerprints {dict(Counter(r['fingerprint'] for r in good))}")

    outs = Counter(r["out"] for r in good)
    n = len(good)
    print(f"\nOutputs: {dict(outs)}")
    bits = [1 if r["out"] == ta else 0 for r in good if r["out"] in (ta, tb)]
    if len(bits) >= 2:
        c1 = sum(bits)
        p, h = mcv_min_entropy([c1, len(bits) - c1], len(bits))
        print(f"  binary samples {len(bits)}  P({ta})={c1 / len(bits):.4f}")
        print(f"  MCV min-entropy (99% bound): {h:.4f} bits/call  [IID assumption; run NIST ea_non_iid on --export]")
        if 0 < c1 < len(bits):
            m = sum(bits) / len(bits)
            var = sum((b - m) ** 2 for b in bits)
            ac1 = sum((bits[i] - m) * (bits[i + 1] - m) for i in range(len(bits) - 1)) / var
            runs = 1 + sum(bits[i] != bits[i + 1] for i in range(len(bits) - 1))
            exp_runs = 1 + 2 * c1 * (len(bits) - c1) / len(bits)
            print(f"  lag-1 autocorrelation {ac1:+.4f}  runs {runs} (expected {exp_runs:.1f} if independent)")

    diffs = [Decimal(r["diff"]) for r in good if r["diff"] is not None]
    print(f"\nSigned diff lp({ta}) - lp({tb}): {len(diffs)} values, {len(set(diffs))} distinct")
    if diffs:
        cl = Counter(diffs).most_common(a.top)
        print(f"  {'value':>16} {'count':>8} {'frac':>7}")
        for v, c in cl:
            print(f"  {str(v):>16} {c:>8} {c / len(diffs):>7.4f}")
        cc = Counter(diffs)
        levels = sorted(cc)
        sym = [levels.index(d) for d in diffs]  # cluster index in time order
        if len(set(sym)) > 1:
            m = sum(sym) / len(sym)
            var = sum((x - m) ** 2 for x in sym)
            ac = [sum((sym[i] - m) * (sym[i + k] - m) for i in range(len(sym) - k)) / var for k in (1, 2, 5, 10)]
            print("  cluster-index autocorrelation lag 1/2/5/10: " + "  ".join(f"{x:+.3f}" for x in ac)
                  + f"  (about +-{2 / math.sqrt(len(sym)):.3f} is noise)")
            # does the previous cluster predict the next one?
            trans = Counter(zip(sym, sym[1:]))
            hits = sum(max(c for (p0, _), c in trans.items() if p0 == p) for p in set(sym[:-1]))
            pc = hits / (len(sym) - 1)
            print(f"  predicting each cluster from the previous one: right {pc:.3f} of the time "
                  f"(vs {max(cc.values()) / len(diffs):.3f} by always guessing the commonest)")
        if a.export_clusters:
            with open(a.export_clusters, "wb") as f:
                f.write(bytes(sym))
            print(f"  wrote {len(sym)} cluster symbols to {a.export_clusters}. "
                  f"NIST: ea_non_iid -v {a.export_clusters} {max(1, (len(levels) - 1).bit_length())}")
        _, hc = mcv_min_entropy(list(cc.values()), len(diffs))
        if hc is not None:
            print(f"  cluster-index MCV min-entropy (99% bound): {hc:.4f} bits/call  [IID assumption]")
        srt = sorted(set(diffs))
        if len(srt) > 1:
            gaps = [float(srt[i + 1] - srt[i]) for i in range(len(srt) - 1)]
            print(f"  smallest gap between distinct values {min(gaps):.3g}  "
                  f"(float32 ulp at |lp| {ulp32(good[0]['lp_a'] or 1):.3g})")
        pos = sum(d > 0 for d in diffs)
        zero = sum(d == 0 for d in diffs)
        print(f"  sign: >0 {pos}  =0 {zero}  <0 {len(diffs) - pos - zero}")
        # consistency: greedy output should match sign of the effective gap.
        # Logprobs are treated as pre-bias (as observed on OpenAI), so eff = diff + bias_a - bias_b.
        def eff(r):
            return float(r["diff"]) + (r["bias_a"] or 0) - (r["bias_b"] or 0)
        chk = [r for r in good if r["diff"] is not None and r["out"] in (ta, tb) and eff(r) != 0]
        mism = sum(1 for r in chk if (eff(r) > 0) != (r["out"] == ta))
        print(f"  output disagrees with sign of diff + bias: {mism}/{len(chk)}  "
              f"(nonzero suggests sampling, post-bias logprobs or hidden variation)")

        for key in ("fingerprint", "provider", "concurrency"):
            groups = defaultdict(list)
            for r in good:
                if r["diff"] is not None:
                    groups[r[key]].append(r["diff"])
            if len(groups) > 1:
                print(f"\n  clusters by {key}:")
                for g, vs in sorted(groups.items(), key=lambda x: str(x[0])):
                    top = ", ".join(f"{v}:{c}" for v, c in Counter(vs).most_common(4))
                    print(f"    {str(g):>14}  n={len(vs):<6} distinct={len(set(vs)):<5} {top}")

        bylat = defaultdict(list)
        for r in good:
            if r["diff"] is not None:
                bylat[Decimal(r["diff"])].append(r["latency"])
        print("\n  median latency by cluster:")
        for v in sorted(bylat):
            ls = sorted(bylat[v])
            print(f"    {str(v):>22}  n={len(ls):<6} median {ls[len(ls) // 2]:.3f}s")

        lat = [(r["latency"], float(r["diff"])) for r in good if r["diff"] is not None]
        if len(lat) > 2:
            xs, ys = zip(*lat)
            mx, my = sum(xs) / len(xs), sum(ys) / len(ys)
            sx = math.sqrt(sum((x - mx) ** 2 for x in xs))
            sy = math.sqrt(sum((y - my) ** 2 for y in ys))
            if sx and sy:
                rr = sum((x - mx) * (y - my) for x, y in lat) / (sx * sy)
                print(f"\n  Pearson r(latency, diff) = {rr:+.4f}")

    if a.export:
        with open(a.export, "wb") as f:
            f.write(bytes(bits))
        print(f"\nWrote {len(bits)} samples (one byte each, 0/1) to {a.export}. "
              f"NIST: ea_non_iid -v {a.export} 1")


# ---------------------------------------------------------------- CLI

def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    m = sub.add_parser("models", help="list cheap models exposing the needed parameters")
    m.add_argument("--endpoints", metavar="MODEL", help="list providers for one model")
    m.add_argument("--limit", type=int, default=40)

    def common(sp):
        sp.add_argument("--model", required=True)
        sp.add_argument("--provider", help="provider slug to pin (fallbacks always disabled)")
        sp.add_argument("--prompt", default=DEFAULT_PROMPT)
        sp.add_argument("--system")
        sp.add_argument("--tok-a", default="1", help="token string counted as bit 1")
        sp.add_argument("--tok-b", default="0", help="token string counted as bit 0")
        sp.add_argument("--seed", type=int)

    pr = sub.add_parser("probe", help="compatibility, precision and bias tests")
    common(pr)
    pr.add_argument("--repeats", type=int, default=5)
    pr.add_argument("--id-a", type=int, help="token ID of --tok-a")
    pr.add_argument("--id-b", type=int, help="token ID of --tok-b")
    pr.add_argument("--bias-steps", type=float, nargs="+", default=[-0.9, -1.1, -1.5, -1.9, -2.1, -2.5])

    c = sub.add_parser("collect", help="repeat one fixed request, store results in SQLite")
    common(c)
    c.add_argument("--n", type=int, default=1000)
    c.add_argument("--concurrency", type=int, default=1)
    c.add_argument("--interval", type=float, default=0, help="seconds between waves")
    c.add_argument("--id-a", type=int, help="token ID of --tok-a (needed for --bias-a)")
    c.add_argument("--id-b", type=int, help="token ID of --tok-b (needed for --bias-b)")
    c.add_argument("--bias-a", type=float, default=0, help="logit bias on token A")
    c.add_argument("--bias-b", type=float, default=0, help="logit bias on token B")
    c.add_argument("--run", help="run label")
    c.add_argument("--db", default="vq.sqlite")

    an = sub.add_parser("analyse", help="clusters, balance, min-entropy, correlation")
    an.add_argument("--db", default="vq.sqlite")
    an.add_argument("--run")
    an.add_argument("--top", type=int, default=15)
    an.add_argument("--errors", action="store_true")
    an.add_argument("--export", metavar="FILE", help="write 0/1 bytes for NIST SP 800-90B tool")
    an.add_argument("--fingerprint", help="only rows served by this system_fingerprint")
    an.add_argument("--export-clusters", metavar="FILE", help="write cluster index per call (one byte each)")

    a = p.parse_args(argv)
    if a.cmd in ("probe", "collect") and not os.environ.get("OPENROUTER_API_KEY"):
        sys.exit("Set OPENROUTER_API_KEY")
    {"models": cmd_models, "probe": cmd_probe, "collect": cmd_collect, "analyse": cmd_analyse}[a.cmd](a)


if __name__ == "__main__":
    main()
