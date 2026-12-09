"""Extract author figures and tables. Run locally with PyMuPDF; no image reconstruction."""
from pathlib import Path
import urllib.request
import hashlib
import json
import fitz

ROOT = Path(__file__).resolve().parent
SOURCES = {
    "neurips2017": ("https://papers.nips.cc/paper_files/paper/2017/file/3f5ee243547dee91fbd053c1c4a845aa-Paper.pdf", 11),
    "arxiv-v7": ("https://arxiv.org/pdf/1706.03762v7", 15),
}
# (source, page number, crop fractions [left, top, right, bottom]).
# Fractions estimated from source-page screenshots; table1 conservatively whole top of p6.
ASSETS = {
    "P24-Fig1": ("neurips2017",3,(.30,.078,.70,.535)),
    "P09-P11-Fig2": ("neurips2017",4,(.165,.076,.835,.38)),
    "P03-Table1": ("neurips2017",6,(.16,.075,.84,.29)),
    "P28-Table2": ("neurips2017",8,(.165,.075,.835,.32)),
    "P29-Table3": ("neurips2017",9,(.165,.075,.835,.50)),
    "P30-Fig3": ("arxiv-v7",13,(.165,.115,.835,.46)),
    "P30-Fig4": ("arxiv-v7",14,(.165,.20,.835,.83)),
    "P30-Fig5": ("arxiv-v7",15,(.165,.22,.835,.82)),
}
docs = {}
for key,(url,expected) in SOURCES.items():
    path=ROOT/(key+".pdf")
    if not path.exists():
        req=urllib.request.Request(url,headers={"User-Agent":"Mozilla/5.0 scholarly figure extraction"})
        with urllib.request.urlopen(req,timeout=60) as response:
            data=response.read()
        if not data.startswith(b"%PDF"):
            raise ValueError("Not a PDF: "+url)
        path.write_bytes(data)
    doc=fitz.open(path)
    if len(doc)!=expected:
        raise ValueError(f"{key}: expected {expected} pages, got {len(doc)}")
    if "Attention Is All You Need" not in doc[0].get_text():
        raise ValueError(f"{key}: unexpected paper title")
    if key=="arxiv-v7" and "1706.03762v7" not in doc[0].get_text():
        raise ValueError("Check arXiv version on first page; v7 required")
    docs[key]=doc
manifest=[]
for name,(src,page_no,frac) in ASSETS.items():
    page=docs[src][page_no-1]
    p=page.rect
    rect=fitz.Rect(p.width*frac[0],p.height*frac[1],p.width*frac[2],p.height*frac[3])
    pix=page.get_pixmap(matrix=fitz.Matrix(300/72,300/72),clip=rect,alpha=False)
    pix.save(ROOT/(name+".png"))
    page.get_pixmap(dpi=120,alpha=False).save(ROOT/(name+"-fullpage.png"))
    out=fitz.open()
    op=out.new_page(width=rect.width,height=rect.height)
    op.show_pdf_page(op.rect,docs[src],page_no-1,clip=rect)
    out.save(ROOT/(name+".pdf"));out.close()
    manifest.append({"asset":name,"source":src,"page":page_no,"crop":frac,
                     "source_sha256":hashlib.sha256((ROOT/(src+".pdf")).read_bytes()).hexdigest(),
                     "png_sha256":hashlib.sha256((ROOT/(name+".png")).read_bytes()).hexdigest()})
(ROOT/"extracted-manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
print("Extracted",len(manifest),"original assets; visually check crops and captions before use.")
