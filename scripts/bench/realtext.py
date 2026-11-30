# realtext.py PORT MODEL: the decode metric the README quotes -- three realistic requests (~600 new tokens, thinking off), client-side timing with streaming:
# TTFT and decode tok/s = (completion tokens - 1) / (last token time - first token time). Engine-agnostic.
import json, sys, time, urllib.request
port, model = sys.argv[1], sys.argv[2]
P = [
 "Write a complete Python module implementing an LRU cache with TTL expiry, thread safety, and type hints. Include docstrings and a short usage example.",
 "Explain, for a backend engineer, how PostgreSQL MVCC works: tuple versions, visibility rules, vacuum, and how long-running transactions cause bloat. Be concrete.",
 "Design a REST API for a library lending system. List the endpoints with methods, request/response JSON examples, status codes and error handling rules.",
]
tot_tok = tot_s = 0
for p in P:
    body = {"model": model, "messages": [{"role": "user", "content": p}], "max_tokens": 600, "temperature": 0, "stream": True,
            "stream_options": {"include_usage": True}, "chat_template_kwargs": {"enable_thinking": False}, "reasoning_effort": "none"}
    t0 = time.time(); first = last = None; n = 0; usage = None
    r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"}), timeout=300)
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:") or line == "data: [DONE]": continue
        d = json.loads(line[5:])
        if d.get("usage"): usage = d["usage"]
        for ch in d.get("choices", []):
            delta = ch.get("delta", {})
            if delta.get("content") or delta.get("reasoning_content"):
                now = time.time(); first = first or now; last = now; n += 1
    ct = (usage or {}).get("completion_tokens", n)
    dec = (ct - 1) / (last - first) if last and last > first else 0
    tot_tok += ct - 1; tot_s += (last - first) if last else 0
    print(f"  ttft {first - t0:5.2f}s  {ct} tok  decode {dec:6.1f} tok/s")
print(f"REALTEXT decode {tot_tok/max(tot_s,1e-9):.1f} tok/s")
