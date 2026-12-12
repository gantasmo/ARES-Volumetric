"""Export Markdown documents to companion PDFs. See README.md for setup and limits."""
import argparse, glob, os, sys, html, textwrap
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent / '.deps'))
parser = argparse.ArgumentParser(description='Export Markdown to companion PDFs with tables, embedded fonts, and page numbers.')
parser.add_argument('sources', nargs='+', help='Markdown paths or glob patterns')
parser.add_argument('--font-dir', type=Path, default=Path('C:/Windows/Fonts'), help='Directory containing Arial TTF variants and consola.ttf')
args = parser.parse_args()
from markdown_it import MarkdownIt
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, LongTable, TableStyle, Preformatted
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.lib.pagesizes import A4
from pypdf import PdfReader

root = Path.cwd()
fonts = args.font_dir
for name, file in [('Arial','arial.ttf'),('Arial-Bold','arialbd.ttf'),('Arial-Italic','ariali.ttf'),('Arial-BoldItalic','arialbi.ttf'),('Code','consola.ttf')]:
    pdfmetrics.registerFont(TTFont(name,str(fonts/file)))
pdfmetrics.registerFontFamily('Arial',normal='Arial',bold='Arial-Bold',italic='Arial-Italic',boldItalic='Arial-BoldItalic')
styles = getSampleStyleSheet()
styles.add(ParagraphStyle(name='Body',fontName='Arial',fontSize=9.5,leading=14,spaceAfter=7,allowWidows=0,allowOrphans=0))
styles.add(ParagraphStyle(name='Cell',fontName='Arial',fontSize=7.6,leading=10,spaceAfter=1,splitLongWords=True))
styles.add(ParagraphStyle(name='CodeBlock',fontName='Code',fontSize=7.4,leading=10,spaceBefore=5,spaceAfter=10,backColor=colors.HexColor('#f1f4f7'),borderPadding=8))
for level in range(1,7):
    styles.add(ParagraphStyle(name=f'H{level}',fontName='Arial-Bold',fontSize={1:21,2:14,3:11}.get(level,10),leading={1:26,2:19,3:15}.get(level,14),spaceBefore=14 if level>1 else 0,spaceAfter=8,textColor=colors.HexColor('#15394d'),keepWithNext=True))
md = MarkdownIt('commonmark').enable('table')

def inline(tokens):
    out=[]
    for t in tokens or []:
        if t.type=='text': out.append(html.escape(t.content))
        elif t.type=='code_inline': out.append('<font name="Code" size="8">'+html.escape(t.content)+'</font>')
        elif t.type in ('softbreak','hardbreak'): out.append(' ' if t.type=='softbreak' else '<br/>')
        elif t.type=='strong_open': out.append('<b>')
        elif t.type=='strong_close': out.append('</b>')
        elif t.type=='em_open': out.append('<i>')
        elif t.type=='em_close': out.append('</i>')
        elif t.type=='link_open':
            href=t.attrGet('href') or ''
            if href.startswith(('https://','http://')): out.append('<link href="'+html.escape(href,quote=True)+'" color="#16698a">')
            else: out.append('<font color="#16698a">')
            t.meta['external']=href.startswith(('https://','http://'))
            link_stack.append(t.meta['external'])
        elif t.type=='link_close': out.append('</link>' if link_stack.pop() else '</font>')
        elif t.type=='image': raise ValueError('Image embedding is not supported by this text-document exporter; use a browser/Pandoc export for illustrated documents.')
    return ''.join(out)

def build(source):
    global link_stack
    link_stack=[]
    tokens=md.parse(source.read_text(encoding='utf-8'))
    story=[]; i=0; lists=[]; prefix=None
    while i<len(tokens):
        t=tokens[i]
        if t.type=='heading_open':
            story.append(Paragraph(inline(tokens[i+1].children),styles['H'+t.tag[1:]])); i+=3; continue
        if t.type in ('bullet_list_open','ordered_list_open'):
            lists.append([t.type=='ordered_list_open',int(t.attrGet('start') or 1)] )
        elif t.type in ('bullet_list_close','ordered_list_close'): lists.pop()
        elif t.type=='list_item_open':
            ordered,num=lists[-1]; prefix=f'{num}.' if ordered else '\u2022'; lists[-1][1]+=1
        elif t.type=='paragraph_open':
            s=styles['Body']
            if lists: s=ParagraphStyle('ListBody',parent=s,leftIndent=14*len(lists),bulletIndent=14*(len(lists)-1),spaceAfter=5)
            story.append(Paragraph(inline(tokens[i+1].children),s,bulletText=prefix)); prefix=None; i+=3; continue
        elif t.type=='fence':
            if t.info.strip().lower()=='mermaid': raise ValueError('Mermaid rendering requires a diagram-capable exporter; refusing to substitute diagram source for a figure.')
            lines=[]
            for line in t.content.rstrip().splitlines():
                lines.extend(textwrap.wrap(line,width=100,replace_whitespace=False,drop_whitespace=False) or [''])
            story.append(Preformatted('\n'.join(lines),styles['CodeBlock']))
        elif t.type=='table_open':
            rows=[]; row=[]; i+=1
            while tokens[i].type!='table_close':
                if tokens[i].type=='tr_open': row=[]
                elif tokens[i].type=='inline': row.append(Paragraph(inline(tokens[i].children),styles['Cell']))
                elif tokens[i].type=='tr_close': rows.append(row)
                i+=1
            n=len(rows[0]); available=A4[0]-88
            widths=[available/n]*n
            if n==3: widths=[available*.23,available*.36,available*.41]
            if n==4: widths=[available*.22,available*.26,available*.26,available*.26]
            table=LongTable(rows,colWidths=widths,repeatRows=1,hAlign='LEFT',spaceBefore=5,spaceAfter=12)
            table.setStyle(TableStyle([('BACKGROUND',(0,0),(-1,0),colors.HexColor('#dce8ef')),('ROWBACKGROUNDS',(0,1),(-1,-1),[colors.white,colors.HexColor('#f5f7f9')]),('VALIGN',(0,0),(-1,-1),'TOP'),('LINEBELOW',(0,0),(-1,0),.6,colors.HexColor('#8ba2b2')),('LEFTPADDING',(0,0),(-1,-1),5),('RIGHTPADDING',(0,0),(-1,-1),5),('TOPPADDING',(0,0),(-1,-1),6),('BOTTOMPADDING',(0,0),(-1,-1),6)]))
            story.append(table)
        elif t.type=='hr': story.append(Spacer(1,10))
        i+=1
    title=next(t.content for t in tokens if t.type=='inline')
    dest=source.with_suffix('.pdf')
    def footer(canvas,doc):
        canvas.saveState(); canvas.setFont('Arial',8); canvas.setFillColor(colors.HexColor('#647786'))
        canvas.drawString(44,24,'ARES | '+source.name)
        canvas.drawRightString(A4[0]-44,24,str(doc.page)); canvas.restoreState()
    doc=SimpleDocTemplate(str(dest),pagesize=A4,rightMargin=44,leftMargin=44,topMargin=42,bottomMargin=44,title=title,author='ARES Volumetric')
    doc.build(story,onFirstPage=footer,onLaterPages=footer)
    reader=PdfReader(str(dest))
    texts=[p.extract_text() for p in reader.pages]
    assert all(t.strip() for t in texts), 'Blank page found'
    assert len(''.join(texts))>len(source.read_text(encoding='utf-8'))*.65, 'Missing content suspected'
    print(f'{os.path.relpath(dest, root)}: {len(reader.pages)} pages, {dest.stat().st_size:,} bytes; text verified')

sources = []
for pattern in args.sources:
    matches = sorted(glob.glob(pattern))
    if not matches: parser.error(f'No source matches: {pattern}')
    for match in matches:
        path = Path(match).resolve()
        if path.suffix.lower() != '.md' or not path.is_file(): parser.error(f'Expected a Markdown file: {path}')
        if path not in sources: sources.append(path)
for source in sources:
    build(source)
