# -*- coding: utf-8 -*-
import sys, zipfile, re
from pathlib import Path

def extract_docx(p: Path) -> str:
    with zipfile.ZipFile(str(p)) as z:
        xml = z.read('word/document.xml').decode('utf-8', errors='replace')
    # paragraph boundaries
    xml = xml.replace('</w:p>', '\n')
    xml = re.sub(r'<w:tab[^>]*/>', '\t', xml)
    xml = re.sub(r'<w:br[^>]*/>', '\n', xml)
    texts = re.findall(r'<w:t[^>]*>(.*?)</w:t>|\n', xml, flags=re.S)
    out = []
    for a, _ in texts if False else []:
        pass
    # simpler: iterate tokens
    res = []
    for m in re.finditer(r'<w:t[^>]*>(.*?)</w:t>|(\n)', xml, flags=re.S):
        if m.group(2) is not None:
            res.append('\n')
        else:
            t = m.group(1)
            t = t.replace('&lt;', '<').replace('&gt;', '>').replace('&amp;', '&').replace('&quot;', '"').replace('&apos;', "'")
            res.append(t)
    txt = ''.join(res)
    txt = re.sub(r'\n{3,}', '\n\n', txt)
    return txt

if __name__ == '__main__':
    src = Path(sys.argv[1]); dst = Path(sys.argv[2])
    t = extract_docx(src)
    dst.write_text(t, encoding='utf-8')
    print(f'WROTE {dst} chars={len(t)}')
