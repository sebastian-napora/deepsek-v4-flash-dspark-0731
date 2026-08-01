#!/usr/bin/env python3
"""bench-0731.py -- standalone benchmark for the DeepSeek-V4-Flash-0731 DSpark cluster.

Measures what actually determines throughput on this stack: speculative-decode
acceptance. tok/s alone is misleading here -- a temperature-0 repetitive prompt
and a temperature-1.0 reasoning prompt can differ 2.5x on identical hardware.

Usage
-----
  ./bench-0731.py                      # suite: per-content-type, direct to vLLM
  ./bench-0731.py --mode peak          # reproduce the README's 78.4 tok/s claim
  ./bench-0731.py --mode compare       # compare proxy aliases (ds4-max vs ds4-max-0 ...)
  ./bench-0731.py --mode all           # everything
  ./bench-0731.py --runs 5             # more repetitions per case
  ./bench-0731.py --json results.json  # also dump raw results

  ./bench-0731.py --target proxy --model ds4-max-0
  ./bench-0731.py --target vllm --port 8890

Notes
-----
* Warms up before measuring. The documented cold-start penalty on this stack is
  ~28% (README: 56.8 tok/s cold vs 78.4 warm), so cold numbers are meaningless.
* Detects whether anything else (your IDE) was hitting the server during the
  run and says so -- concurrent load roughly halves per-stream throughput, and
  a benchmark that silently averages over it is worse than no benchmark.
* Reads acceptance metrics out of the container logs for the test window.
"""

import argparse
import json
import re
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

CONTAINER = "vllm-dspark-0731"

# (label, category, prompt, max_tokens, temperature, thinking)
SUITE = [
    ("repetitive/structured", "structured",
     "Count from 1 to 300, separated by commas.", 1200, 0.0, None),
    ("json generation", "structured",
     "Generate a JSON array of 40 user objects with fields id, name, email, age, active. "
     "Output ONLY the JSON.", 900, 0.0, None),
    ("code generation", "code",
     "Write a complete Python implementation of a binary search tree with insert, delete, "
     "and in-order traversal. Include type hints and docstrings.", 700, 0.0, None),
    ("code + explanation", "code",
     "Write a Python LRU cache using OrderedDict, then explain its time complexity.", 600, 0.0, None),
    ("prose", "prose",
     "Explain how photosynthesis works to a curious 10-year-old, in two paragraphs.", 500, 0.0, None),
    ("prose reasoning", "prose",
     "Explain the tradeoffs between optimistic and pessimistic locking in databases.", 600, 0.0, None),
]

PEAK_PROMPT = "Count from 1 to 300, separated by commas."


def post(url, body, timeout):
    data = json.dumps(body).encode()
    req = urllib.request.Request(
        url, data=data,
        headers={"Content-Type": "application/json", "Authorization": "Bearer local"},
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as r:
        payload = json.load(r)
    return time.monotonic() - t0, payload


def docker_logs_since(seconds):
    try:
        out = subprocess.run(
            ["docker", "logs", "--since", f"{int(seconds)+2}s", CONTAINER],
            capture_output=True, text=True, timeout=30,
        )
        return (out.stdout or "") + (out.stderr or "")
    except Exception:
        return ""


def window_stats(seconds):
    """Acceptance / concurrency / JIT stalls from the container log for the window."""
    log = docker_logs_since(seconds)
    acc = [float(m) for m in re.findall(r"Avg Draft acceptance rate: ([\d.]+)%", log)]
    alen = [float(m) for m in re.findall(r"Mean acceptance length: ([\d.]+)", log)]
    running = [int(m) for m in re.findall(r"Running: (\d+) reqs", log)]
    jit = len(re.findall(r"JIT compilation during inference", log))
    return {
        "acceptance_mean": statistics.mean(acc) if acc else None,
        "acceptance_max": max(acc) if acc else None,
        "accept_len_mean": statistics.mean(alen) if alen else None,
        "max_concurrency": max(running) if running else None,
        "jit_stalls": jit,
    }


def run_case(url, model, prompt, max_tokens, temperature, thinking, runs, timeout):
    results = []
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": temperature,
    }
    if thinking is not None:
        body["chat_template_kwargs"] = {"thinking": thinking}

    # warm the specific shape first; discarded
    try:
        post(url, dict(body, max_tokens=min(64, max_tokens)), timeout)
    except Exception:
        pass

    for _ in range(runs):
        try:
            dt, payload = post(url, body, timeout)
        except urllib.error.HTTPError as e:
            return {"error": f"HTTP {e.code}: {e.read()[:200].decode(errors='replace')}"}
        except Exception as e:
            return {"error": str(e)[:200]}
        ct = payload.get("usage", {}).get("completion_tokens", 0)
        results.append({"tokens": ct, "seconds": dt, "tps": ct / dt if dt else 0.0})
    tps = [r["tps"] for r in results]
    return {
        "runs": results,
        "tps_mean": statistics.mean(tps),
        "tps_max": max(tps),
        "tps_min": min(tps),
        "tokens_mean": statistics.mean(r["tokens"] for r in results),
        "sec_mean": statistics.mean(r["seconds"] for r in results),
    }


def monitor(minutes, interval=30):
    """Passive mode: send NOTHING, just watch the container logs while you use
    the IDE, then report what actually happened.

    This is the honest way to measure real-world performance. Synthetic
    benchmarks tell you the ceiling; this tells you what your actual workload
    gets, including whatever prompt mix and concurrency you really produce.
    """
    total_s = int(minutes * 60)
    print(f"\n[monitor] watching container logs for {minutes:g} min -- "
          f"generating NO load of my own.")
    print("          Use your IDE normally now. Ctrl-C stops early and still reports.\n")

    start = time.monotonic()
    last_req = 0
    try:
        while True:
            elapsed = time.monotonic() - start
            if elapsed >= total_s:
                break
            time.sleep(min(interval, total_s - elapsed))
            elapsed = time.monotonic() - start
            log = docker_logs_since(elapsed)
            reqs = len(re.findall(r"POST /v1/chat/completions.*200 OK", log))
            gen = [float(m) for m in re.findall(r"Avg generation throughput: ([\d.]+) tokens/s", log)]
            active = [g for g in gen if g > 0]
            cur = f"{statistics.mean(active):.1f}" if active else "idle"
            print(f"    {elapsed/60:>4.1f} min  requests={reqs:<4} (+{reqs-last_req})  "
                  f"mean gen throughput={cur} tok/s")
            last_req = reqs
    except KeyboardInterrupt:
        print("\n    (stopped early)")

    elapsed = time.monotonic() - start
    log = docker_logs_since(elapsed)

    reqs = re.findall(r"POST /v1/chat/completions.*200 OK", log)
    gen = [float(m) for m in re.findall(r"Avg generation throughput: ([\d.]+) tokens/s", log)]
    prompt_tp = [float(m) for m in re.findall(r"Avg prompt throughput: ([\d.]+) tokens/s", log)]
    acc = [float(m) for m in re.findall(r"Avg Draft acceptance rate: ([\d.]+)%", log)]
    alen = [float(m) for m in re.findall(r"Mean acceptance length: ([\d.]+)", log)]
    running = [int(m) for m in re.findall(r"Running: (\d+) reqs", log)]
    pfx = [float(m) for m in re.findall(r"Prefix cache hit rate: ([\d.]+)%", log)]
    jit = re.findall(r"JIT compilation during inference: (\w+)", log)
    errs = len(re.findall(r"(?i)\berror\b|traceback", log))

    active = [g for g in gen if g > 0]

    print("\n" + "=" * 74)
    print(f"  MONITOR RESULTS -- {elapsed/60:.1f} min of real traffic")
    print("=" * 74)
    print(f"  completed requests   : {len(reqs)}")
    print(f"  errors in log        : {errs}")
    print(f"  JIT compile stalls   : {len(jit)}"
          + (f"  {sorted(set(jit))}" if jit else "  (good -- warmup is holding)"))
    if active:
        s = sorted(active)
        print(f"  generation throughput: mean {statistics.mean(active):.1f}  "
              f"median {s[len(s)//2]:.1f}  min {min(active):.1f}  max {max(active):.1f} tok/s")
        print(f"                         ({len(active)} active samples of {len(gen)} total)")
    else:
        print("  generation throughput: IDLE -- no traffic seen. Was the IDE actually running?")
    if prompt_tp:
        ap = [p for p in prompt_tp if p > 0]
        if ap:
            print(f"  prefill throughput   : mean {statistics.mean(ap):.0f} tok/s")
    if acc:
        print(f"  draft acceptance     : mean {statistics.mean(acc):.1f}%  "
              f"min {min(acc):.1f}%  max {max(acc):.1f}%")
    if alen:
        print(f"  accepted length      : mean {statistics.mean(alen):.2f}/6  max {max(alen):.2f}")
    if running:
        print(f"  concurrency          : max {max(running)}  mean {statistics.mean(running):.1f}")
    if pfx:
        print(f"  prefix cache hit     : max {max(pfx):.1f}%")

    if acc:
        m = statistics.mean(acc)
        print()
        if m >= 75:
            print("  Acceptance is high -- mostly structured/repetitive or temperature-0 work.")
        elif m >= 55:
            print("  Acceptance is mid -- a normal mixed code+prose workload.")
        else:
            print("  Acceptance is low. Usually means temperature-1.0 aliases (ds4-max /")
            print("  ds4-high) or prose-heavy prompts. ds4-max-0 or ds4-non-thinking")
            print("  (both temperature 0) accept far more drafts and run faster.")
    print("=" * 74)

    return {
        "minutes": elapsed / 60, "requests": len(reqs), "errors": errs,
        "jit_stalls": len(jit), "jit_kernels": sorted(set(jit)),
        "gen_mean": statistics.mean(active) if active else None,
        "gen_max": max(active) if active else None,
        "gen_min": min(active) if active else None,
        "acceptance_mean": statistics.mean(acc) if acc else None,
        "accept_len_mean": statistics.mean(alen) if alen else None,
        "max_concurrency": max(running) if running else None,
        "prefix_cache_max": max(pfx) if pfx else None,
    }


def fmt_row(label, r):
    if "error" in r:
        return f"  {label:<24} ERROR: {r['error']}"
    return (f"  {label:<24} {r['tps_mean']:>6.1f} tok/s "
            f"(min {r['tps_min']:>5.1f} / max {r['tps_max']:>5.1f})  "
            f"{r['tokens_mean']:>6.0f} tok  {r['sec_mean']:>6.2f}s")


def main():
    ap = argparse.ArgumentParser(description="Benchmark DeepSeek-V4-Flash-0731 DSpark.")
    ap.add_argument("--mode", choices=["suite", "peak", "compare", "all", "monitor"],
                    default="suite")
    ap.add_argument("--minutes", type=float, default=5,
                    help="monitor mode: how long to watch (default 5)")
    ap.add_argument("--target", choices=["vllm", "proxy"], default="vllm")
    ap.add_argument("--port", type=int, default=None, help="default 8890 vllm / 11111 proxy")
    ap.add_argument("--model", default=None, help="default deepseek-v4-flash-0731 / ds4-non-thinking")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--aliases", default="ds4-non-thinking,ds4-max-0,ds4-high,ds4-max",
                    help="compare mode: comma-separated proxy aliases")
    ap.add_argument("--json", default=None, help="write raw results here")
    args = ap.parse_args()

    port = args.port or (8890 if args.target == "vllm" else 11111)
    model = args.model or ("deepseek-v4-flash-0731" if args.target == "vllm" else "ds4-non-thinking")
    url = f"http://127.0.0.1:{port}/v1/chat/completions"

    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=5).read()
    except Exception as e:
        sys.exit(f"ERROR: {args.target} not reachable on port {port} ({e}). "
                 f"Start it with ./run-0731.sh")

    print("=" * 74)
    print(f"  DeepSeek-V4-Flash-0731 benchmark -- target={args.target}:{port} runs={args.runs}")
    print("=" * 74)

    out = {"target": args.target, "port": port, "runs": args.runs, "sections": {}}
    t_start = time.monotonic()

    # Passive mode is exclusive: it must not generate load of its own, so it
    # returns before any of the synthetic sections run.
    if args.mode == "monitor":
        res = monitor(args.minutes)
        if args.json:
            with open(args.json, "w") as f:
                json.dump({"mode": "monitor", "result": res}, f, indent=2)
            print(f"  raw results -> {args.json}")
        return

    if args.mode in ("peak", "all"):
        print("\n[peak] README methodology: temperature 0, warm, repetitive prompt")
        print("       README claims 78.4 tok/s @ 98.9% acceptance, 5.95/6 accepted\n")
        t0 = time.monotonic()
        r = run_case(url, model, PEAK_PROMPT, 1200, 0.0, None, max(args.runs, 3), args.timeout)
        print(fmt_row("peak (count to 300)", r))
        w = window_stats(time.monotonic() - t0)
        if w["acceptance_mean"] is not None:
            print(f"       acceptance {w['acceptance_mean']:.1f}% (max {w['acceptance_max']:.1f}%), "
                  f"accepted length {w['accept_len_mean']:.2f}/6")
        out["sections"]["peak"] = {"result": r, "window": w}

    if args.mode in ("suite", "all"):
        print("\n[suite] per-content-type (this is where real-world numbers come from)\n")
        t0 = time.monotonic()
        sec = {}
        for label, cat, prompt, mt, temp, think in SUITE:
            r = run_case(url, model, prompt, mt, temp, think, args.runs, args.timeout)
            print(fmt_row(label, r))
            sec[label] = {"category": cat, "result": r}
        w = window_stats(time.monotonic() - t0)
        by_cat = {}
        for label, d in sec.items():
            if "error" in d["result"]:
                continue
            by_cat.setdefault(d["category"], []).append(d["result"]["tps_mean"])
        print("\n  by category:")
        for cat, vals in by_cat.items():
            print(f"    {cat:<12} {statistics.mean(vals):>6.1f} tok/s  (n={len(vals)})")
        if w["acceptance_mean"] is not None:
            print(f"\n  acceptance over suite: {w['acceptance_mean']:.1f}% mean, "
                  f"accepted length {w['accept_len_mean']:.2f}/6")
        out["sections"]["suite"] = {"cases": sec, "window": w, "by_category":
                                    {k: statistics.mean(v) for k, v in by_cat.items()}}

    if args.mode in ("compare", "all"):
        purl = "http://127.0.0.1:11111/v1/chat/completions"
        try:
            urllib.request.urlopen("http://127.0.0.1:11111/v1/models", timeout=5).read()
        except Exception:
            print("\n[compare] SKIPPED -- proxy not reachable on 11111")
        else:
            print("\n[compare] proxy aliases, identical reasoning prompt")
            print("          watch tokens-generated, not just tok/s: greedy thinking")
            print("          produces far shorter chains for the same answer\n")
            prompt = ("A farmer must cross a river with a wolf, a goat, and a cabbage. "
                      "The boat holds the farmer plus one item. The wolf eats the goat if "
                      "left alone; the goat eats the cabbage. Give the full crossing sequence.")
            sec = {}
            for alias in [a.strip() for a in args.aliases.split(",") if a.strip()]:
                t0 = time.monotonic()
                # Send only model+messages: each alias carries its own
                # temperature / max_tokens / thinking kwargs in the proxy
                # config, and overriding them here would defeat the comparison.
                body = {"model": alias, "messages": [{"role": "user", "content": prompt}]}
                try:
                    dt, payload = post(purl, body, args.timeout)
                    ct = payload["usage"]["completion_tokens"]
                    msg = payload["choices"][0]["message"]
                    reason = msg.get("reasoning_content") or ""
                    answer = msg.get("content") or ""
                    fin = payload["choices"][0].get("finish_reason")
                    w = window_stats(time.monotonic() - t0)
                    acc = f"{w['acceptance_mean']:.1f}%" if w["acceptance_mean"] is not None else "n/a"
                    print(f"  {alias:<20} {ct:>5} tok {dt:>6.2f}s {ct/dt:>5.1f} tok/s  "
                          f"accept={acc}  think={len(reason):>5}ch  answer={len(answer):>5}ch  {fin}")
                    sec[alias] = {"tokens": ct, "seconds": dt, "tps": ct / dt,
                                  "reasoning_chars": len(reason), "answer_chars": len(answer),
                                  "finish_reason": fin, "window": w}
                except Exception as e:
                    print(f"  {alias:<20} ERROR: {str(e)[:120]}")
                    sec[alias] = {"error": str(e)[:200]}
            out["sections"]["compare"] = sec

    # honesty check: was anything else using the server?
    total = time.monotonic() - t_start
    w = window_stats(total)
    print("\n" + "=" * 74)
    if w["max_concurrency"] and w["max_concurrency"] > 1:
        print(f"  WARNING: max concurrency {w['max_concurrency']} during this run -- something")
        print("  else (your IDE?) was hitting the server. Per-stream tok/s is diluted;")
        print("  re-run with the IDE idle for clean single-stream numbers.")
    else:
        print("  Clean run: no competing traffic detected (max concurrency 1).")
    if w["jit_stalls"]:
        print(f"  WARNING: {w['jit_stalls']} Triton JIT compile(s) during the run -- those")
        print("  requests were stalled. Run ./warmup-0731.sh and benchmark again.")
    print(f"  total wall time: {total:.1f}s")
    print("=" * 74)
    out["overall_window"] = w
    out["wall_seconds"] = total

    if args.json:
        with open(args.json, "w") as f:
            json.dump(out, f, indent=2)
        print(f"  raw results -> {args.json}")


if __name__ == "__main__":
    main()
