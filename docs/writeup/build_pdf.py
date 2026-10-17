"""Build writeup.pdf from writeup.md: a minimal markdown -> HTML step (headings, paragraphs, bullets, tables, one
image, **bold**, *italic*), styled for print, then headless Chrome prints it to PDF.

Run: python3 docs/writeup/build_pdf.py
"""
import base64
import html
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).parent
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"

CSS = """
@page { size: Letter; margin: 0.5in 0.7in; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; color: #1a1a1a; font-size: 9.9pt;
       line-height: 1.4; }
h1 { font-size: 18pt; margin: 0 0 2pt; letter-spacing: -0.2pt; }
h2 { font-size: 12.5pt; margin: 12pt 0 4pt; padding-bottom: 3pt; border-bottom: 1.5px solid #2a78d6; }
p { margin: 5pt 0; }
em { color: #52514e; }
ul { margin: 4pt 0 6pt; padding-left: 16pt; }
li { margin: 2.5pt 0; }
table { border-collapse: collapse; margin: 6pt 0 8pt; font-size: 9.6pt; width: 100%; }
th { text-align: left; font-weight: 600; border-bottom: 1.5px solid #1a1a1a; padding: 2.2pt 8pt 2.2pt 0; }
td { border-bottom: 1px solid #e4e3df; padding: 2.2pt 8pt 2.2pt 0; }
td:not(:first-child), th:not(:first-child) { text-align: right; }
img { width: 86%; margin: 2pt 7% 0; }
h2, table, img { break-inside: avoid; }
h2 { break-after: avoid; }
"""


def inline(s: str) -> str:
    s = html.escape(s, quote=False)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*(?!\s)(.+?)(?<!\s)\*(?!\*)", r"<em>\1</em>", s)
    return s


def to_html(md: str) -> str:
    out, para, i = [], [], 0
    lines = md.splitlines()

    def flush():
        if para:
            out.append(f"<p>{inline(' '.join(para))}</p>")
            para.clear()

    while i < len(lines):
        ln = lines[i].rstrip()
        if not ln.strip():
            flush()
        elif ln.startswith("# "):
            flush(); out.append(f"<h1>{inline(ln[2:])}</h1>")
        elif ln.startswith("## "):
            flush(); out.append(f"<h2>{inline(ln[3:])}</h2>")
        elif m := re.match(r"!\[(.*?)\]\((.*?)\)", ln):
            flush()
            data = base64.b64encode((HERE / m.group(2)).read_bytes()).decode()
            out.append(f'<img alt="{html.escape(m.group(1))}" src="data:image/png;base64,{data}">')
        elif ln.startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            head, body = rows[0], [r for r in rows[2:]]
            t = "<table><thead><tr>" + "".join(f"<th>{inline(c)}</th>" for c in head) + "</tr></thead><tbody>"
            t += "".join("<tr>" + "".join(f"<td>{inline(c)}</td>" for c in r) + "</tr>" for r in body)
            out.append(t + "</tbody></table>")
            continue
        elif ln.startswith("- "):
            flush()
            items = []
            while i < len(lines) and lines[i].startswith("- "):
                items.append(lines[i][2:].strip())
                i += 1
            out.append("<ul>" + "".join(f"<li>{inline(x)}</li>" for x in items) + "</ul>")
            continue
        else:
            para.append(ln.strip())
        i += 1
    flush()
    return "\n".join(out)


def main(src: str = "writeup.md", out: str = "natgas_storage_nowcast_writeup.pdf"):
    body = to_html((HERE / src).read_text())
    page = f"<!doctype html><html><head><meta charset='utf-8'><title>EIA storage nowcast</title><style>{CSS}</style></head><body>{body}</body></html>"
    html_path = HERE / "writeup.html"
    html_path.write_text(page)
    pdf = HERE / out
    subprocess.run([CHROME, "--headless", "--disable-gpu", "--no-pdf-header-footer", f"--print-to-pdf={pdf}",
                    html_path.as_uri()], check=True, capture_output=True)
    print(pdf)


if __name__ == "__main__":
    import sys
    main(*sys.argv[1:3])
