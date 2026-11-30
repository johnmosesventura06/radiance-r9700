# ds41ct-diverge.py OUT.json REF.json [PORT]: per prompt of ds41-greedy.py, where OUT first differs from REF:
# the character and (with the lane up on PORT, /tokenize) the token index of the common prefix.
import json, sys, urllib.request
out, ref = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
port = sys.argv[3] if len(sys.argv) > 3 else "8190"
def ntok(s):
    try:
        r = urllib.request.urlopen(urllib.request.Request(f"http://127.0.0.1:{port}/tokenize",
            data=json.dumps({"content": s}).encode(), headers={"Content-Type": "application/json"}), timeout=30)
        return len(json.load(r).get("tokens", []))
    except Exception as e:
        return "? (" + e.__class__.__name__ + ")"
for i, (a, b) in enumerate(zip(out, ref)):
    if a == b:
        print("prompt %d: identical (%d chars)" % (i, len(a)))
        continue
    c = next((k for k in range(min(len(a), len(b))) if a[k] != b[k]), min(len(a), len(b)))
    print("prompt %d: first difference at char %d, token ~%s" % (i, c, ntok(b[:c])))
    print("   ref %r" % b[max(0, c - 40):c + 40])
    print("   out %r" % a[max(0, c - 40):c + 40])
