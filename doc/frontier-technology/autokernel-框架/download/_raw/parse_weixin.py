# -*- coding: utf-8 -*-
import json
import re
from pathlib import Path

raw_dir = Path(__file__).resolve().parent
html_path = raw_dir / "weixin.html"
text = html_path.read_text(encoding="utf-8", errors="replace")
print("len", len(text))

def first(pats):
    for pat in pats:
        m = re.search(pat, text, re.S)
        if m:
            return m.group(1)
    return None

title = first([
    r'var msg_title = "(.*?)"',
    r'property="og:title" content="(.*?)"',
])
nick = first([
    r'var nickname = htmlDecode\("(.*?)"\)',
    r'var nickname = "(.*?)"',
    r'id="js_name">(.*?)</',
])
ctime = first([
    r'var createTime = "(.*?)"',
    r'id="publish_time"[^>]*>(.*?)</',
])
print("TITLE", title)
print("NICK", nick)
print("TIME", ctime)

m = re.search(r'id="js_content"[^>]*>(.*)</div>\s*<script', text, re.S)
if not m:
    m = re.search(r'id="js_content"[^>]*>(.*)', text, re.S)
print("js_content found", bool(m), "len", len(m.group(1)) if m else 0)
content = m.group(1) if m else ""
(raw_dir / "js_content.html").write_text(content, encoding="utf-8")

imgs = re.findall(r"<img[^>]+>", content)
print("img tags", len(imgs))
records = []
for i, tag in enumerate(imgs):
    src = None
    for attr in ["data-src", "src", "data-original"]:
        mm = re.search(attr + r'="([^"]+)"', tag)
        if mm and mm.group(1) and not mm.group(1).startswith("data:"):
            src = mm.group(1)
            break
    fmt = None
    mm = re.search(r'data-type="([^"]+)"', tag)
    if mm:
        fmt = mm.group(1)
    mm = re.search(r'data-w="([^"]+)"', tag)
    w = mm.group(1) if mm else ""
    mm = re.search(r'data-ratio="([^"]+)"', tag)
    ratio = mm.group(1) if mm else ""
    rec = {"idx": i, "fmt": fmt, "w": w, "ratio": ratio, "src": src}
    records.append(rec)
    print("IMG", i, fmt, w, ratio, (src or "")[:220])

print("video", len(re.findall(r"<video", content)))
print("table", len(re.findall(r"<table", content)))
print("pre", len(re.findall(r"<pre", content)))
print("code", len(re.findall(r"<code", content)))
print("svg", len(re.findall(r"<svg", content)))

# also look for formula images / math
print("mathjax", "mathjax" in content.lower() or "katex" in content.lower())

(raw_dir / "images_meta.json").write_text(
    json.dumps({"title": title, "nick": nick, "time": ctime, "images": records}, ensure_ascii=False, indent=2),
    encoding="utf-8",
)
print("saved", len(records), "image records")
