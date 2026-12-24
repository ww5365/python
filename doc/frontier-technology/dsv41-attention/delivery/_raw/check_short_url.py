# -*- coding: utf-8 -*-
import re
import ssl
import urllib.request
from pathlib import Path

raw_dir = Path(__file__).resolve().parent
url = "https://mp.weixin.qq.com/s/QzftZMu9uO0h-xwHXLrdvg"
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
    final_url = resp.geturl()
out = raw_dir / "weixin_short.html"
out.write_bytes(data)
text = data.decode("utf-8", errors="replace")
print("final_url", final_url)
print("bytes", len(data))
for pat in [
    r'og:title" content="([^"]+)"',
    r'og:url" content="([^"]+)"',
    r'var nickname = htmlDecode\("([^"]*)"\)',
    r'var msg_title = \'([^\']+)\'',
    r'mid: "" \|\| "(\d+)"',
    r'var biz = "" \|\| "([^"]*)"',
]:
    m = re.search(pat, text)
    print(pat, "=>", m.group(1) if m else None)
print("has js_content", "id=\"js_content\"" in text)
print("title inner", re.search(r'js_title_inner">([^<]+)', text).group(1) if re.search(r'js_title_inner">([^<]+)', text) else None)
