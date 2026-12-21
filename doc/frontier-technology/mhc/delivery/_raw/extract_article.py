# -*- coding: utf-8 -*-
import html
import json
import re
from pathlib import Path

raw_dir = Path(__file__).resolve().parent
content = (raw_dir / "js_content.html").read_text(encoding="utf-8")

# dump a readable outline: headings, captions, nearby text
# strip scripts
content_clean = re.sub(r"<script[\s\S]*?</script>", "", content)

# find img positions and surrounding text
for m in re.finditer(r"<img[^>]+>", content_clean):
    start = max(0, m.start() - 400)
    end = min(len(content_clean), m.end() + 400)
    snippet = content_clean[start:end]
    snippet = re.sub(r"<[^>]+>", " ", snippet)
    snippet = html.unescape(re.sub(r"\s+", " ", snippet)).strip()
    print("=" * 80)
    print("IMG CONTEXT:", snippet[:500])

print("\n\n===== FULL TEXT =====\n")
text = re.sub(r"<br\s*/?>", "\n", content_clean)
text = re.sub(r"</p>", "\n", text)
text = re.sub(r"</h[1-6]>", "\n", text)
text = re.sub(r"</li>", "\n", text)
text = re.sub(r"</tr>", "\n", text)
text = re.sub(r"<[^>]+>", "", text)
text = html.unescape(text)
text = re.sub(r"\n{3,}", "\n\n", text)
(raw_dir / "article_text.txt").write_text(text, encoding="utf-8")
print(text[:8000])
print("\n... total chars", len(text))

# tables
tables = re.findall(r"<table[\s\S]*?</table>", content_clean)
print("tables", len(tables))
for i, t in enumerate(tables):
    tt = re.sub(r"<[^>]+>", " | ", t)
    tt = html.unescape(re.sub(r"\s+", " ", tt))
    print("TABLE", i, tt[:800])
