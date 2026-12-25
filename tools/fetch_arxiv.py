import urllib.request, sys, json, re
ids = ["2610.22588", "2612.26040", "2604.21106", "2610.40325", "2612.21644"]
url = "http://export.arxiv.org/api/query?id_list=%s&max_results=10" % ",".join(ids)
req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (research ledger)"})
raw = urllib.request.urlopen(req, timeout=60).read().decode("utf-8")
open("/workspace/query-again/research/raw/arxiv_atom.xml", "w").write(raw) if False else None
import os
os.makedirs("/workspace/query-again/research/raw", exist_ok=True)
open("/workspace/query-again/research/raw/arxiv_atom.xml", "w").write(raw)
import xml.etree.ElementTree as ET
ns = {"a": "http://www.w3.org/2005/Atom"}
root = ET.fromstring(raw)
out = []
for e in root.findall("a:entry", ns):
    out.append({
        "id": e.find("a:id", ns).text,
        "title": " ".join(e.find("a:title", ns).text.split()),
        "published": e.find("a:published", ns).text,
        "updated": e.find("a:updated", ns).text,
        "authors": [x.find("a:name", ns).text for x in e.findall("a:author", ns)],
        "summary": " ".join(e.find("a:summary", ns).text.split()),
    })
print(json.dumps(out, indent=1, ensure_ascii=False))
