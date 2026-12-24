# -*- coding: utf-8 -*-
import html
import re
from pathlib import Path

raw_dir = Path(__file__).resolve().parent
content = (raw_dir / "js_content.html").read_text(encoding="utf-8")
content_clean = re.sub(r"<script[\s\S]*?</script>", "", content)

for m in re.finditer(r"<img[^>]+>", content_clean):
    start = max(0, m.start() - 300)
    end = min(len(content_clean), m.end() + 300)
    snippet = content_clean[start:end]
    snippet = re.sub(r"<[^>]+>", " ", snippet)
    snippet = html.unescape(re.sub(r"\s+", " ", snippet)).strip()
    print("=" * 80)
    print("IMG CONTEXT:", snippet[:600])

text = re.sub(r"<br\s*/?>", "\n", content_clean)
text = re.sub(r"</p>", "\n", text)
text = re.sub(r"</h[1-6]>", "\n", text)
text = re.sub(r"</li>", "\n", text)
text = re.sub(r"</tr>", "\n", text)
text = re.sub(r"<[^>]+>", "", text)
text = html.unescape(text)
text = re.sub(r"\n{3,}", "\n\n", text)
(raw_dir / "article_text.txt").write_text(text, encoding="utf-8")
print("\n===== FULL TEXT TAIL =====\n")
print(text[-4000:])
print("\nTOTAL CHARS", len(text))
print("HEADINGS:")
for h in re.findall(r"<h[1-3][^>]*>(.*?)</h[1-3]>", content_clean, re.S):
    print("-", html.unescape(re.sub(r"<[^>]+>", "", h)).strip())
