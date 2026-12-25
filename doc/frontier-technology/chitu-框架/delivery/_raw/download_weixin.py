# -*- coding: utf-8 -*-
import ssl
import urllib.request
from pathlib import Path

raw_dir = Path(__file__).resolve().parent
url = "https://mp.weixin.qq.com/s/K1n8wcjgZc-hZVcyB5d4Yg"
ua = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
req = urllib.request.Request(
    url,
    headers={"User-Agent": ua, "Referer": "https://mp.weixin.qq.com/"},
)
ctx = ssl.create_default_context()
with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
    data = resp.read()
    print("status", getattr(resp, "status", None), "final", resp.geturl(), "bytes", len(data))
(raw_dir / "weixin.html").write_bytes(data)
print("saved", (raw_dir / "weixin.html").stat().st_size)
