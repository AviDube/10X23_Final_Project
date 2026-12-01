"""Minimal Markdown -> self-contained HTML for the writeup (headings, paragraphs, nested bullets, tables, images
embedded as base64, **bold**, *italic*, `code`). Usage: python md_to_html.py in.md out.html"""
import base64
import html
import os
import re
import sys

src, dst = sys.argv[1], sys.argv[2]
D = os.path.dirname(os.path.abspath(src))


def inline(t):
    t = html.escape(t, quote=False)
    t = re.sub(r'`([^`]+)`', r'<code>\1</code>', t)
    t = re.sub(r'\*\*(.+?)\*\*', r'<strong>\1</strong>', t)
    t = re.sub(r'(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])', r'<em>\1</em>', t)
    return t


out, lines, i = [], open(src).read().split('\n'), 0
while i < len(lines):
    ln = lines[i]
    if not ln.strip():
        i += 1; continue
    m = re.match(r'(#{1,3}) (.*)', ln)
    if m:
        out.append(f'<h{len(m.group(1))}>{inline(m.group(2))}</h{len(m.group(1))}>'); i += 1; continue
    m = re.match(r'!\[(.*?)\]\((.*?)\)', ln)
    if m:
        b = base64.b64encode(open(os.path.join(D, m.group(2)), 'rb').read()).decode()
        out.append(f'<img alt="{html.escape(m.group(1))}" src="data:image/png;base64,{b}">'); i += 1; continue
    if ln.startswith('|'):
        rows = []
        while i < len(lines) and lines[i].startswith('|'):
            rows.append([c.strip() for c in lines[i].strip().strip('|').split('|')]); i += 1
        h, body = rows[0], [r for r in rows[2:]]
        out.append('<div class="tw"><table><thead><tr>' + ''.join(f'<th>{inline(c)}</th>' for c in h) + '</tr></thead><tbody>'
                   + ''.join('<tr>' + ''.join(f'<td>{inline(c)}</td>' for c in r) + '</tr>' for r in body) + '</tbody></table></div>')
        continue
    if re.match(r'\s*- ', ln):
        depth, buf = -1, []
        while i < len(lines) and re.match(r'\s*- ', lines[i]):
            d = (len(lines[i]) - len(lines[i].lstrip())) // 2
            while depth < d: buf.append('<ul>'); depth += 1
            while depth > d: buf.append('</li></ul>'); depth -= 1
            if buf[-1] != '<ul>': buf.append('</li>')
            buf.append('<li>' + inline(lines[i].strip()[2:])); i += 1
        buf.append('</li>');
        while depth > 0: buf.append('</ul></li>'); depth -= 1
        buf.append('</ul>'); out.append(''.join(buf)); continue
    para = []
    while i < len(lines) and lines[i].strip() and not re.match(r'(#|\||!\[|\s*- )', lines[i]):
        para.append(lines[i]); i += 1
    out.append('<p>' + inline(' '.join(para)) + '</p>')

title = re.sub(r'<.*?>', '', out[0]) if out else 'Results'
css = """:root{--bg:#fcfcfb;--ink:#0b0b0b;--ink2:#52514e;--line:#e4e3df;--code:#f0efec}
body{background:var(--bg);color:var(--ink);font:15px/1.55 -apple-system,"Segoe UI",Helvetica,Arial,sans-serif;max-width:1000px;margin:32px auto;padding:0 16px}
h1{font-size:26px;line-height:1.25;margin:0 0 6px}h2{font-size:20px;margin-top:38px;border-bottom:1px solid var(--line);padding-bottom:4px}
img{max-width:100%;height:auto;display:block;margin:16px 0 4px;border:1px solid var(--line);border-radius:6px}
.tw{overflow-x:auto;margin:12px 0}table{border-collapse:collapse;font-size:13.5px}
th,td{border-bottom:1px solid var(--line);padding:6px 10px;text-align:left;vertical-align:top}th{color:var(--ink2);font-weight:600}
td:not(:first-child),th:not(:first-child){white-space:nowrap}
code{background:var(--code);padding:1px 4px;border-radius:3px;font-size:13px}em{color:var(--ink2)}li{margin:3px 0}"""
open(dst, 'w').write(f'<!doctype html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">'
                     f'<title>iVideoGPT BAIR results</title><style>{css}</style></head><body>{"".join(out)}</body></html>')
print(dst, os.path.getsize(dst) // 1024, 'KB')
