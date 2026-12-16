"""Build flat English source files for Editorial Manager from the bilingual working copy.

Run 'make' first. The PDF and highlights.txt are separate submission items.
"""
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED

def inline_tex(stem):
    src = Path(stem + '.tex').read_text()
    def insert(match):
        return inline_tex(match[1]).rstrip()
    return re.sub(r'\\input\{([A-Za-z0-9_/]+)\}', insert, src)

def read_arg(text, pos):
    assert text[pos] == '{'
    depth = 0
    for idx in range(pos, len(text)):
        if text[idx - 1] != '\\':
            if text[idx] == '{':
                depth += 1
            elif text[idx] == '}':
                depth -= 1
                if not depth:
                    return text[pos+1:idx], idx+1
    raise ValueError('Unclosed bilingual argument')

def english_only(text):
    text = re.sub(r'\\ifdefined\\chineseedition.*?\\else\n(.*?)\\fi',r'\1',text, count=1,flags=re.S)
    text = re.sub(r'\\ifdefined\\chineseedition\\linespread\{[\d.]+\}\\fi','',text)
    text = text.replace(r'  \newcommand{\bi}[2]{#1}','')
    text = text.replace('figures/#1.pdf','#1.pdf')
    text = text.replace('Author fields are in authors.tex.', 'Complete the fields after the article title before submitting.')
    while r'\bi{' in text:
        at=text.index(r'\bi{')
        eng,pos=read_arg(text,at+3)
        _,end=read_arg(text,pos)
        text=text[:at]+eng+text[end:]
    text=re.sub(r'\\figfile\{(Figure_[A-Za-z0-9]+)\}', r'\\includegraphics[width=\\linewidth]{\1.pdf}', text)
    text=text.replace(r'\newcommand{\figfile}[1]{\includegraphics[width=\linewidth]{#1.pdf}}','')
    assert not re.search(r'[\u4e00-\u9fff]|chineseedition|\\input\{|figures/|\\bi\{|\\figfile\{|/Volumes/',text)
    return text

def bibliography(text):
    keys={k.strip() for field in re.findall(r'\\cite\{(.+?)\}',text) for k in field.split(',')}
    items={}
    for item in re.split(r'(?=^@\w+\{)',Path('references.bib').read_text(),flags=re.M):
        m=re.match(r'^@\w+\{([^,]+),',item)
        if m and m[1] in keys:
            items[m[1]]=item[:item.rfind('}')+1].strip()
    assert items.keys()==keys,keys.difference(items.keys())
    return '\n\n'.join(items.values())+'\n'

if __name__=='__main__':
    tex=english_only(inline_tex('main'))
    bib=bibliography(tex)
    media=re.findall(r'\\includegraphics\[.*?\]\{(Figure_\w+\.pdf)\}',tex)
    assert len(set(media))==len(media) and media
    with ZipFile('Applied_Energy_LaTeX.zip','w',compression=ZIP_DEFLATED) as archive:
        archive.writestr('manuscript.tex',tex)
        archive.writestr('references.bib',bib)
        archive.write('main.bbl','manuscript.bbl')
        for fname in media:
            archive.write(Path('figures')/fname,fname)
    print('Flat English source files prepared with',len(media),'figures.')
