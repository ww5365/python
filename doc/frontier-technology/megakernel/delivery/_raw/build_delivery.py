# -*- coding: utf-8 -*-
"""Build digest.md, source.json, publish.html and ZIP from article.md."""
from __future__ import print_function

import base64
import hashlib
import json
import os
import re
import zipfile
from datetime import datetime
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parent.parent
ARTICLE = ROOT / "article.md"
DIGEST = ROOT / "digest.md"
SOURCE = ROOT / "source.json"
HTML_PATH = ROOT / "publish.html"
IMG_DIR = ROOT / "images"
ZIP_PATH = ROOT / "megakernel-inference-insight-delivery.zip"

TITLE = "推理技术洞察｜Megakernel：Decode 真正要收的，是启动空泡、跨算子预取和执行边界"

FIG_CAPTIONS = {
    "images/fig01.png": "图 1　公开解读文章的总览图。图中并列了斯坦福、Inferact、NVIDIA CentML 和浪潮超节点的成绩。这些数字口径不同，后文按一手材料拆开，不把它们当成同一基准上的横向排名。",
    "images/fig02.png": "图 2　左：小算子串行执行，启动、收尾和访存等待把 SM 空出来。右：多卡之间频繁通信，若同步点过粗，一张卡算完也要等其他卡。这张图是机制示意，不是某次实测波形。",
    "images/fig03.png": "图 3　上：传统「一个算子一个 kernel」。下：在一个 megakernel 内按依赖重排加载、计算和输出。图是公开解读的示意，对应的一手机制是 Hazy 的 instruction-interpreter，以及 MPK 的 SM 级 t Graph。",
    "images/fig04.png": "图 4　上：每层独立启动、计算、退出。下：一次启动后常驻，层间改走设备侧同步。图中「92 层」对应 Kimi K3 的公开实现口径；Hazy 的学术原型是 Llama-1B 的 16 层前向，不是同一模型。",
    "images/fig05.png": "图 5　上：计算和搬运串行，中间留下空泡。下：同一时间段内边算边搬。右侧的 0.69 µs 和 AllReduce 降低 3.5 倍，来自浪潮 SD200 Ultra 发布材料，属于超节点互连优化，不是 megakernel 单独贡献。",
    "images/fig06.png": "图 6　左：MPK 一类编译器把高层描述收成面向特定硬件的巨内核。右：模型在环，按画像、生成、跑测、迭代改融合策略。后者对应浪潮公开材料里的「K3 优化 K3」，以及 NVIDIA 博客里的 agent-assisted kernel 开发。",
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 16), b""):
            h.update(chunk)
    return h.hexdigest()


def mime_of(path):
    ext = path.suffix.lower()
    return {
        ".png": "image/png",
        ".jpg": "image/jpeg",
        ".jpeg": "image/jpeg",
        ".gif": "image/gif",
        ".webp": "image/webp",
    }.get(ext, "application/octet-stream")


def b64_of(path):
    data = path.read_bytes()
    return "data:%s;base64,%s" % (mime_of(path), base64.b64encode(data).decode("ascii"))


def write_digest(article_text):
    text = article_text
    def repl(m):
        alt, src = m.group(1), m.group(2)
        cap = FIG_CAPTIONS.get(src, alt)
        return "（纯文字版省略配图）%s" % cap
    text = re.sub(r"!\[([^\]]*)\]\((images/[^)]+)\)", repl, text)
    # drop leftover caption lines that immediately follow, to avoid duplication
    lines = text.splitlines()
    out = []
    skip_next_caption = False
    for line in lines:
        if line.startswith("（纯文字版省略配图）"):
            out.append(line)
            skip_next_caption = True
            continue
        if skip_next_caption:
            if not line.strip():
                continue
            if re.match(r"^图 \d+", line.strip()):
                skip_next_caption = False
                continue
            skip_next_caption = False
        out.append(line)
    DIGEST.write_text("\n".join(out).rstrip() + "\n", encoding="utf-8")


def write_source():
    images = []
    for p in sorted(IMG_DIR.glob("*")):
        if not p.is_file():
            continue
        images.append({
            "file": "images/" + p.name,
            "bytes": p.stat().st_size,
            "sha256": sha256_file(p),
            "mime": mime_of(p),
            "caption": FIG_CAPTIONS.get("images/" + p.name, ""),
        })
    payload = {
        "title": TITLE,
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "primary_article": {
            "title": "一个程序跑完 92 层：Megakernel 如何把几百次启动合并成一次",
            "account": "老许漫谈AIInfra",
            "url": "https://mp.weixin.qq.com/s/Ws-FusF-O5IXnbFEE20TbQ",
            "published_at": "2026-10-24 07:10+08:00",
            "note": "正文开头不出现公众号、作者、日期和原文链接，这些信息只放在参考资料。",
        },
        "first_hand_sources": [
            {"name": "Hazy Research Look Ma, No Bubbles", "url": "https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles"},
            {"name": "HazyResearch/Megakernels", "url": "https://github.com/HazyResearch/Megakernels"},
            {"name": "MPK paper", "url": "https://arxiv.org/abs/2512.22219"},
            {"name": "MPK project page", "url": "https://catalyst.cs.cmu.edu/projects/mpk.html"},
            {"name": "Inferact TPU megakernels blog", "url": "https://inferact.ai/blog/tpu-megakernels"},
            {"name": "Inferact/tpu-megakernels", "url": "https://github.com/Inferact/tpu-megakernels"},
            {"name": "vLLM Kimi K3 megakernel blog", "url": "https://vllm.ai/blog/2026-10-16-kimi-k3-megakernel"},
            {"name": "VDCores paper", "url": "https://arxiv.org/abs/2605.03190"},
            {"name": "Understanding GPU Megakernels", "url": "https://arxiv.org/abs/2611.00495"},
            {"name": "Inspur SD200 Ultra announcement", "url": "https://www.ieisystem.com/about/news/23425.html"},
        ],
        "images": images,
        "gif_count": 0,
        "formula_note": "原文以机制示意图为主，无独立公式图和 GIF。",
        "offline": True,
    }
    SOURCE.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def md_to_html(article_text, image_map):
    html = markdown.markdown(
        article_text,
        extensions=["tables", "fenced_code", "sane_lists", "nl2br"],
        output_format="html5",
    )
    def img_repl(m):
        src = m.group(1)
        alt = m.group(2)
        data = image_map.get(src, src)
        fname = os.path.basename(src)
        return (
            '<figure class="fig" data-filename="%s">'
            '<img src="%s" alt="%s" data-filename="%s" />'
            '<div class="img-actions">'
            '<button type="button" class="mini" data-act="zoom">放大</button>'
            '<button type="button" class="mini" data-act="copyimg">复制图片</button>'
            '<button type="button" class="mini" data-act="saveimg">保存原图</button>'
            "</div></figure>"
        ) % (fname, data, alt, fname)
    html = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>',
        lambda m: img_repl_from_md(m.group(2), m.group(1), image_map),
        html,
    )
    html = re.sub(
        r'<img alt="([^"]*)" src="([^"]+)"\s*/?>',
        lambda m: img_repl_from_md(m.group(2), m.group(1), image_map),
        html,
    )
    # wrap tables
    html = html.replace("<table>", '<div class="table-wrap"><table>')
    html = html.replace("</table>", "</table></div>")
    # heading ids
    def hid(m):
        tag, inner = m.group(1), m.group(2)
        text = re.sub(r"<[^>]+>", "", inner)
        slug = re.sub(r"\s+", "-", text.strip())
        slug = re.sub(r"[^\w\u4e00-\u9fff\-｜]+", "", slug)
        return '<%s id="%s">%s</%s>' % (tag, slug, inner, tag)
    html = re.sub(r"<(h[1-3])>(.*?)</\1>", hid, html, flags=re.S)
    return html


def img_repl_from_md(src, alt, image_map):
    data = image_map.get(src, src)
    fname = os.path.basename(src)
    return (
        '<figure class="fig" data-filename="%s">'
        '<img src="%s" alt="%s" data-filename="%s" />'
        '<div class="img-actions">'
        '<button type="button" class="mini" data-act="zoom">放大</button>'
        '<button type="button" class="mini" data-act="copyimg">复制图片</button>'
        '<button type="button" class="mini" data-act="saveimg">保存原图</button>'
        "</div></figure>"
    ) % (fname, data, alt, fname)


HTML_TEMPLATE = r'''<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>__TITLE__</title>
<style>
:root {
  --bg: #f4f6f8;
  --paper: #ffffff;
  --ink: #1f2933;
  --muted: #5f6b76;
  --line: #e4e8ec;
  --accent: #0f6e8c;
  --accent-2: #134e63;
  --code-bg: #f6f8fa;
  --ok: #0f7b4c;
  --shadow: 0 10px 30px rgba(16, 24, 40, 0.08);
}
* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--ink);
  font-family: "Segoe UI", "PingFang SC", "Microsoft YaHei", sans-serif; }
body { line-height: 1.75; }
.toolbar {
  position: sticky; top: 0; z-index: 20;
  background: rgba(255,255,255,0.96); border-bottom: 1px solid var(--line);
  backdrop-filter: blur(8px);
}
.toolbar-inner {
  max-width: 1180px; margin: 0 auto; padding: 10px 20px;
  display: flex; flex-wrap: wrap; gap: 8px; align-items: center;
}
.toolbar .brand { font-weight: 700; color: var(--accent-2); margin-right: 8px; }
button, .toolbar label {
  border: 1px solid #cfd8df; background: #fff; color: var(--ink);
  border-radius: 8px; padding: 6px 10px; cursor: pointer; font-size: 13px;
}
button.primary { background: var(--accent); color: #fff; border-color: var(--accent); }
button:hover { filter: brightness(0.98); }
.toolbar label { display: inline-flex; align-items: center; gap: 6px; }
.layout { max-width: 1180px; margin: 0 auto; padding: 20px; display: grid;
  grid-template-columns: 240px 1fr; gap: 20px; }
nav.toc {
  position: sticky; top: 68px; align-self: start;
  background: var(--paper); border: 1px solid var(--line); border-radius: 12px;
  padding: 14px; box-shadow: var(--shadow); max-height: calc(100vh - 88px); overflow: auto;
}
nav.toc h2 { margin: 0 0 8px; font-size: 14px; color: var(--muted); font-weight: 600; }
nav.toc a { display: block; color: var(--ink); text-decoration: none; font-size: 13px;
  padding: 4px 0; border-bottom: 1px dashed #eef2f5; }
nav.toc a:hover { color: var(--accent); }
nav.toc a.sub { padding-left: 12px; color: var(--muted); }
article.paper {
  background: var(--paper); border: 1px solid var(--line); border-radius: 12px;
  padding: 36px 42px 48px; box-shadow: var(--shadow);
}
article.paper h1, article.paper h2, article.paper h3 { scroll-margin-top: 84px; }
article.paper h1 { font-size: 28px; line-height: 1.35; margin: 0 0 18px; }
article.paper h2 { font-size: 22px; margin: 32px 0 12px; padding-top: 8px;
  border-top: 1px solid var(--line); color: var(--accent-2); }
article.paper h3 { font-size: 18px; margin: 22px 0 10px; color: #244656; }
article.paper p { margin: 0 0 12px; }
article.paper ul, article.paper ol { margin: 0 0 14px; padding-left: 1.3em; }
article.paper li { margin: 4px 0; }
article.paper blockquote {
  margin: 12px 0; padding: 8px 14px; border-left: 3px solid var(--accent);
  background: #f3fafc; color: #345;
}
.table-wrap { overflow: auto; margin: 12px 0 18px; }
table { border-collapse: collapse; width: 100%; font-size: 14px; }
th, td { border: 1px solid #d9e2e8; padding: 8px 10px; text-align: left; vertical-align: top; }
th { background: #eaf5f8; }
code { font-family: Consolas, "Sarasa Mono SC", monospace; font-size: 0.92em;
  background: var(--code-bg); padding: 1px 5px; border-radius: 4px; }
pre { background: #0f1720; color: #e6edf3; padding: 14px 16px; border-radius: 10px;
  overflow: auto; line-height: 1.55; }
pre code { background: transparent; color: inherit; padding: 0; }
.fig { margin: 16px 0 8px; text-align: center; }
.fig img { max-width: 100%; height: auto; border: 1px solid var(--line); border-radius: 8px;
  cursor: zoom-in; background: #fff; }
.img-actions { display: flex; justify-content: center; gap: 8px; margin-top: 8px; }
.mini { font-size: 12px; padding: 4px 8px; }
.caption, article.paper p:has(+ .fig), .fig + p { color: var(--muted); }
.status { color: var(--ok); font-size: 12px; min-width: 8em; }
.lightbox {
  display: none; position: fixed; inset: 0; background: rgba(10,16,22,0.86);
  z-index: 50; align-items: center; justify-content: center; padding: 24px;
}
.lightbox.show { display: flex; }
.lightbox img { max-width: 96vw; max-height: 92vh; background: #fff; border-radius: 8px; }
.lightbox .close {
  position: absolute; top: 16px; right: 16px; background: #fff; border: 0;
  border-radius: 999px; width: 36px; height: 36px; font-size: 20px;
}
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; }
  nav.toc { position: relative; top: 0; max-height: none; }
  article.paper { padding: 22px 16px 32px; }
}
</style>
</head>
<body>
<div class="toolbar" id="toolbar">
  <div class="toolbar-inner">
    <span class="brand">内网发布页</span>
    <button type="button" class="primary" id="btnCopyRich">一键复制图文</button>
    <button type="button" id="btnCopyText">复制纯文字版</button>
    <button type="button" id="btnCopyTitle">复制标题</button>
    <button type="button" id="btnCopyMd">复制 Markdown</button>
    <label><input type="checkbox" id="chkTitle" checked /> 正文包含标题</label>
    <span class="status" id="status"></span>
  </div>
</div>
<div class="layout">
  <nav class="toc" id="toc"><h2>目录</h2></nav>
  <article class="paper" id="article">
    __ARTICLE_HTML__
  </article>
</div>
<div class="lightbox" id="lightbox"><button class="close" id="lbClose" type="button">×</button><img id="lbImg" alt="" /></div>
<script>
(function () {
  var article = document.getElementById("article");
  var statusEl = document.getElementById("status");
  var chkTitle = document.getElementById("chkTitle");
  var titleText = __TITLE_JSON__;
  var markdownText = __MARKDOWN_JSON__;

  function setStatus(msg) {
    statusEl.textContent = msg;
    setTimeout(function () { if (statusEl.textContent === msg) statusEl.textContent = ""; }, 2200);
  }

  function buildToc() {
    var toc = document.getElementById("toc");
    var heads = article.querySelectorAll("h1, h2, h3");
    heads.forEach(function (h) {
      if (!h.id) return;
      var a = document.createElement("a");
      a.href = "#" + h.id;
      a.textContent = h.textContent;
      if (h.tagName === "H3") a.className = "sub";
      toc.appendChild(a);
    });
  }

  function articleClone(includeTitle, withImages) {
    var clone = article.cloneNode(true);
    clone.querySelectorAll(".img-actions").forEach(function (n) { n.remove(); });
    if (!includeTitle) {
      var h1 = clone.querySelector("h1");
      if (h1) h1.remove();
    }
    if (!withImages) {
      clone.querySelectorAll("figure.fig").forEach(function (fig) {
        var img = fig.querySelector("img");
        var p = document.createElement("p");
        p.textContent = "【配图】" + ((img && img.alt) || "");
        fig.replaceWith(p);
      });
    }
    return clone;
  }

  function fallbackCopyHtml(html) {
    var box = document.createElement("div");
    box.contentEditable = "true";
    box.innerHTML = html;
    box.style.position = "fixed";
    box.style.left = "-9999px";
    document.body.appendChild(box);
    var range = document.createRange();
    range.selectNodeContents(box);
    var sel = window.getSelection();
    sel.removeAllRanges();
    sel.addRange(range);
    var ok = document.execCommand("copy");
    document.body.removeChild(box);
    sel.removeAllRanges();
    if (!ok) throw new Error("execCommand copy failed");
  }

  function fallbackCopyText(text) {
    var ta = document.createElement("textarea");
    ta.value = text;
    document.body.appendChild(ta);
    ta.select();
    var ok = document.execCommand("copy");
    document.body.removeChild(ta);
    if (!ok) throw new Error("execCommand copy failed");
  }

  function copyHtmlAndText(html, text) {
    if (navigator.clipboard && window.ClipboardItem) {
      var item = new ClipboardItem({
        "text/html": new Blob([html], { type: "text/html" }),
        "text/plain": new Blob([text], { type: "text/plain" })
      });
      return navigator.clipboard.write([item]).catch(function () {
        fallbackCopyHtml(html);
      });
    }
    fallbackCopyHtml(html);
    return Promise.resolve();
  }

  function copyPlain(text) {
    if (navigator.clipboard && navigator.clipboard.writeText) {
      return navigator.clipboard.writeText(text).catch(function () {
        fallbackCopyText(text);
      });
    }
    fallbackCopyText(text);
    return Promise.resolve();
  }

  document.getElementById("btnCopyTitle").onclick = function () {
    copyPlain(titleText).then(function () { setStatus("已复制标题"); })
      .catch(function (err) { setStatus("复制失败：" + err); });
  };

  document.getElementById("btnCopyMd").onclick = function () {
    var md = markdownText;
    if (!chkTitle.checked) md = md.replace(/^# .*\n+/, "");
    copyPlain(md).then(function () { setStatus("已复制 Markdown"); })
      .catch(function (err) { setStatus("复制失败：" + err); });
  };

  document.getElementById("btnCopyRich").onclick = function () {
    var clone = articleClone(chkTitle.checked, true);
    var html = '<div>' + clone.innerHTML + "</div>";
    copyHtmlAndText(html, clone.innerText).then(function () { setStatus("已复制图文，可直接粘贴"); })
      .catch(function (err) { setStatus("复制失败：" + err); });
  };

  document.getElementById("btnCopyText").onclick = function () {
    var clone = articleClone(chkTitle.checked, false);
    copyPlain(clone.innerText).then(function () { setStatus("已复制纯文字版"); })
      .catch(function (err) { setStatus("复制失败：" + err); });
  };

  article.addEventListener("click", function (ev) {
    var btn = ev.target.closest("button.mini");
    var img = ev.target.closest("img");
    if (img && img.closest(".fig")) {
      openLightbox(img.src);
      return;
    }
    if (!btn) return;
    var fig = btn.closest("figure.fig");
    var image = fig.querySelector("img");
    var act = btn.getAttribute("data-act");
    if (act === "zoom") openLightbox(image.src);
    if (act === "saveimg") saveImage(image);
    if (act === "copyimg") copyImage(image);
  });

  function openLightbox(src) {
    document.getElementById("lbImg").src = src;
    document.getElementById("lightbox").classList.add("show");
  }
  document.getElementById("lbClose").onclick = function () {
    document.getElementById("lightbox").classList.remove("show");
  };
  document.getElementById("lightbox").addEventListener("click", function (ev) {
    if (ev.target.id === "lightbox") document.getElementById("lightbox").classList.remove("show");
  });

  function saveImage(img) {
    var a = document.createElement("a");
    a.href = img.src;
    a.download = img.getAttribute("data-filename") || "figure.png";
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setStatus("已开始保存原图");
  }

  function copyImage(img) {
    fetch(img.src).then(function (r) { return r.blob(); }).then(function (blob) {
      if (navigator.clipboard && window.ClipboardItem) {
        return navigator.clipboard.write([new ClipboardItem({ "image/png": blob })]);
      }
      throw new Error("当前浏览器不支持复制图片");
    }).then(function () { setStatus("已复制图片"); })
      .catch(function () { setStatus("复制图片失败，请改用保存原图"); });
  }

  buildToc();
})();
</script>
</body>
</html>
'''


def escape_textarea(text):
    return text.replace("&", "&amp;").replace("</textarea>", "&lt;/textarea&gt;")


def build_html(article_text):
    image_map = {}
    for p in IMG_DIR.glob("*"):
        if p.is_file():
            image_map["images/" + p.name] = b64_of(p)
    article_html = md_to_html(article_text, image_map)
    html = HTML_TEMPLATE
    html = html.replace("__TITLE__", TITLE)
    html = html.replace("__TITLE_JSON__", json.dumps(TITLE, ensure_ascii=False))
    html = html.replace("__ARTICLE_HTML__", article_html)
    html = html.replace("__MARKDOWN_JSON__", json.dumps(article_text, ensure_ascii=False))
    HTML_PATH.write_text(html, encoding="utf-8")


def build_zip():
    if ZIP_PATH.exists():
        ZIP_PATH.unlink()
    with zipfile.ZipFile(ZIP_PATH, "w", zipfile.ZIP_DEFLATED) as zf:
        for name in ["publish.html", "article.md", "digest.md", "source.json"]:
            zf.write(ROOT / name, arcname=name)
        for p in sorted(IMG_DIR.glob("*")):
            if p.is_file():
                zf.write(p, arcname="images/" + p.name)


def qa():
    html = HTML_PATH.read_text(encoding="utf-8")
    problems = []
    if "http://" in html or "https://" in html:
        # references in article body may contain urls; that's content, not resource dependency
        pass
    for bad in ["cdn.", "googleapis", "unpkg", "jsdelivr", "wx.qq.com", "res.wx.qq.com"]:
        if bad in html:
            problems.append("external marker: " + bad)
    if html.count("data:image/png;base64,") < 6:
        problems.append("base64 images < 6")
    if "一键复制图文" not in html:
        problems.append("missing copy button")
    article = ARTICLE.read_text(encoding="utf-8")
    head = article.split("## 7.")[0]
    if "老许漫谈" in head:
        problems.append("source account leaked before references")
    if "mp.weixin.qq.com" in head:
        problems.append("source url leaked before references")
    if "我们的总结与思考" not in article:
        problems.append("missing independent summary section")
    if TITLE not in article.splitlines()[0]:
        problems.append("title mismatch")
    print("html bytes", HTML_PATH.stat().st_size)
    print("zip bytes", ZIP_PATH.stat().st_size)
    print("problems", problems or "none")
    return problems


def main():
    article_text = ARTICLE.read_text(encoding="utf-8")
    write_digest(article_text)
    write_source()
    build_html(article_text)
    build_zip()
    qa()


if __name__ == "__main__":
    main()
