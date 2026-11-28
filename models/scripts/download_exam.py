import json, sys, os, urllib.request
from concurrent.futures import ThreadPoolExecutor
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
with open(src, encoding="utf-8") as manifest:
    rows = [json.loads(line) for line in manifest if line.strip()]
def get(r):
    pid = int(r["photo_id"]); url = r["photo_url"]
    ext = url.rsplit(".", 1)[-1].lower()
    path = os.path.join(out, f"{pid}.{ext}")
    if os.path.exists(path) and os.path.getsize(path) > 0: return pid, "cached"
    last = None
    for u in (url.replace("/original.", "/large."), url):
        for _ in range(3):
            try:
                with urllib.request.urlopen(urllib.request.Request(u, headers={"User-Agent": "exam-fetch/1.0"}), timeout=30) as resp:
                    data = resp.read()
                open(path, "wb").write(data); return pid, "ok " + u.split("/")[-1]
            except Exception as e:
                last = e
    return pid, f"FAIL {last}"
with ThreadPoolExecutor(32) as ex:
    res = list(ex.map(get, rows))
fails = [r for r in res if r[1].startswith("FAIL")]
print("done", len(res), "fails", len(fails), fails[:5])
if fails:
    sys.exit(1)
