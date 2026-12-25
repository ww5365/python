# -*- coding: utf-8 -*-
import json
import ssl
import urllib.request
from pathlib import Path

root = Path(__file__).resolve().parent.parent / "firsthand"
root.mkdir(parents=True, exist_ok=True)
ua = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
ctx = ssl.create_default_context()

FILES = [
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/README.md"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/README.zh-CN.md"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/NOTICE"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/docs/4p4d.svg"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/README.md"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/docs/HARDWARE.md"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/NOTICE"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/results/online/online.csv"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/results/offline/offline.csv"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/results/online/summary.json"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/results/offline/summary.json"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/results/microbenchmarks/lingqu_p2p_handoff.json"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/results/microbenchmarks/tiered_engram_ub_embed.json"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/dt950/results/microbenchmarks/v41f_qkv_lora_28c.json"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/b200/README.md"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/b200/docs/HARDWARE.md"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/b200/NOTICE"),
    ("autokernel-sz/main", "https://raw.githubusercontent.com/autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d/main/b200/results/microbenchmarks/nvlink_engram_exact.json"),
    ("ww5365/br01", "https://raw.githubusercontent.com/ww5365/autokernel-deepseek-v4.1-flash-4p4d/br01/README.md"),
    ("ww5365/br01", "https://raw.githubusercontent.com/ww5365/autokernel-deepseek-v4.1-flash-4p4d/br01/README.zh-CN.md"),
    ("ww5365/br01", "https://raw.githubusercontent.com/ww5365/autokernel-deepseek-v4.1-flash-4p4d/br01/dt950/README.md"),
    ("ww5365/br01", "https://raw.githubusercontent.com/ww5365/autokernel-deepseek-v4.1-flash-4p4d/br01/dt950/results/online/online.csv"),
    ("ww5365/br01", "https://raw.githubusercontent.com/ww5365/autokernel-deepseek-v4.1-flash-4p4d/br01/dt950/results/offline/offline.csv"),
    ("ww5365/br01", "https://raw.githubusercontent.com/ww5365/vllm-ascend/br01/README.md"),
    ("ww5365/br01", "https://raw.githubusercontent.com/ww5365/vllm-ascend/br01/README.zh.md"),
    ("deepseek-ai/DeepInfer", "https://raw.githubusercontent.com/deepseek-ai/DeepInfer/main/README.md"),
]


def dest_for(group, url):
    rel = url.split("githubusercontent.com/", 1)[1]
    # owner/repo/ref/path
    parts = rel.split("/", 3)
    path = parts[3] if len(parts) == 4 else parts[-1]
    out = root / group.replace("/", "_") / path
    out.parent.mkdir(parents=True, exist_ok=True)
    return out


results = []
for group, url in FILES:
    dest = dest_for(group, url)
    req = urllib.request.Request(url, headers={"User-Agent": ua})
    try:
        with urllib.request.urlopen(req, context=ctx, timeout=60) as resp:
            data = resp.read()
            status = getattr(resp, "status", None)
        dest.write_bytes(data)
        print("OK", status, len(data), dest.relative_to(root))
        results.append({"group": group, "url": url, "path": str(dest.relative_to(root)), "bytes": len(data), "ok": True})
    except Exception as e:
        print("FAIL", url, e)
        results.append({"group": group, "url": url, "ok": False, "error": str(e)})

(root / "download_log.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
print("done", sum(1 for r in results if r.get("ok")), "/", len(results))
