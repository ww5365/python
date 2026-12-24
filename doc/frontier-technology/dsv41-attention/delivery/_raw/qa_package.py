# -*- coding: utf-8 -*-
import json
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent.parent
html = (root / "publish.html").read_text(encoding="utf-8")
article = (root / "article.md").read_text(encoding="utf-8")
digest = (root / "digest.md").read_text(encoding="utf-8")
source = json.loads((root / "source.json").read_text(encoding="utf-8"))
zip_path = root / "dsv41-attention-inference-insight-delivery.zip"

print("html_base64", html.count("data:image/png;base64,"))
print("html_zoom", html.count('data-act="zoom"'))
print("html_copyimg", html.count('data-act="copyimg"'))
print("html_saveimg", html.count('data-act="saveimg"'))
print("html_short_url", "QzftZMu9uO0h-xwHXLrdvg" in html)
print("html_old_url", "2247483864" in html)
print("html_wx_script", "wx.qq.com" in html or "res.wx.qq.com" in html)
print("html_cdn", any(x in html for x in ["cdn.", "jsdelivr", "unpkg", "googleapis"]))
print("article_sections", all(s in article for s in [
    "## 1. 技术背景与核心问题",
    "## 2. 核心技术原理与架构设计",
    "## 3. 关键实现机制与优化策略",
    "## 4. 性能数据与收益分析",
    "## 5. 对我们现有推理业务的启发",
    "## 6. 我们的总结与思考",
    "## 7. 参考资料",
]))
print("digest_no_md_images", "![" not in digest)
print("source_url", source["primary_article"]["url"])
print("source_images", len(source["images"]))
with zipfile.ZipFile(zip_path) as zf:
    names = zf.namelist()
    print("zip_names", names)
    print("zip_ok", zf.testzip() is None)
print("images", sorted(p.name for p in (root / "images").glob("*")))
