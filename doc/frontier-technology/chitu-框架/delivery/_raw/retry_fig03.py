# -*- coding: utf-8 -*-
import ssl
import urllib.request
from pathlib import Path
from PIL import Image
import io

ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
ctx = ssl.create_default_context()
base = "https://mmbiz.qpic.cn/mmbiz_jpg/5L8bhP5dIqFPxVncscLl5p0F7PmT01zibCxshGCszHMibSU6QdBt8dNrKDmOCiaC9AHkCNXjS4utJwJKZdxfIQbdHlj1KBKVeBmADGL08ibVEoI"
urls = [
    base + "/0?wx_fmt=jpeg&from=appmsg",
    base + "/0?wx_fmt=jpeg",
    base + "/0",
    base + "/0?wx_fmt=png",
    base + "/640?wx_fmt=jpeg&tp=webp&wxfrom=5&wx_lazy=1",
    "https://mmbiz.qpic.cn/sz_mmbiz_jpg/5L8bhP5dIqFPxVncscLl5p0F7PmT01zibCxshGCszHMibSU6QdBt8dNrKDmOCiaC9AHkCNXjS4utJwJKZdxfIQbdHlj1KBKVeBmADGL08ibVEoI/0?wx_fmt=jpeg",
]
out = Path(__file__).resolve().parent / "fig03_try"
out.mkdir(exist_ok=True)
for i, url in enumerate(urls):
    req = urllib.request.Request(url, headers={"User-Agent": ua, "Referer": "https://mp.weixin.qq.com/"})
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=30) as resp:
            data = resp.read()
            ctype = resp.headers.get("Content-Type", "")
        im = Image.open(io.BytesIO(data))
        dest = out / ("try%d.bin" % i)
        dest.write_bytes(data)
        print(i, len(data), ctype, im.size, im.format, url[-40:])
    except Exception as e:
        print(i, "FAIL", e, url[-40:])
