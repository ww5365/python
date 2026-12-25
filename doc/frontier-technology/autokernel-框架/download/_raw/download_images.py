# -*- coding: utf-8 -*-
import json
import ssl
import urllib.request
from pathlib import Path

raw_dir = Path(__file__).resolve().parent
img_dir = raw_dir.parent / "images"
img_dir.mkdir(parents=True, exist_ok=True)

meta = json.loads((raw_dir / "images_meta.json").read_text(encoding="utf-8"))
ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
ctx = ssl.create_default_context()


def fetch(url, dest):
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Referer": "https://mp.weixin.qq.com/"})
    with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
        data = resp.read()
        ctype = resp.headers.get("Content-Type", "")
    dest.write_bytes(data)
    return len(data), ctype


results = []
content_idx = 0
for rec in meta["images"]:
    src = rec.get("src")
    if not src:
        print("skip empty", rec["idx"])
        continue
    src = src.replace("&amp;", "&")
    ratio = rec.get("ratio") or ""
    try:
        ratio_f = float(ratio) if ratio else 1.0
    except ValueError:
        ratio_f = 1.0
    # skip thin account banners and footer QR icons
    if ratio_f < 0.1 or rec["idx"] >= 6:
        print("skip non-content", rec["idx"], "ratio", ratio, src[:80])
        continue
    orig = src.replace("/640?", "/0?").replace("/640&", "/0&")
    if orig.endswith("/640"):
        orig = orig[:-4] + "/0"
    ext = rec.get("fmt") or "png"
    if ext == "jpeg":
        ext = "jpg"
    name = "fig{:02d}.{}".format(content_idx + 1, ext)
    dest = img_dir / name
    try:
        size, ctype = fetch(orig, dest)
        used = orig
    except Exception as e:
        print("orig fail", orig, e)
        size, ctype = fetch(src, dest)
        used = src
    print("saved", name, size, ctype, "w=", rec.get("w"), "ratio=", ratio)
    results.append({
        "file": name,
        "source_url": used,
        "fallback_url": src,
        "bytes": size,
        "content_type": ctype,
        "declared_width": rec.get("w"),
        "ratio": rec.get("ratio"),
        "fmt": rec.get("fmt"),
        "weixin_idx": rec["idx"],
    })
    content_idx += 1

(raw_dir / "download_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("done", len(results))
