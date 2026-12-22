"""Artifact checks and reproducible overview sheets for final native figures."""
from pathlib import Path
import sys,json,hashlib,xml.etree.ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'.analysis_libs'),str(ROOT/'.beijing_data_libs')]
from PIL import Image,ImageChops,ImageOps,ImageDraw
from pypdf import PdfReader
BASE=ROOT/'outputs/beijing_optimization_20261117'
QA=BASE/'figure_QA';QA.mkdir(exist_ok=True)
FOLDERS=[BASE/'legacy_figures_verified',BASE/'figures',BASE/'retrospective_figures',
    BASE/'retrospective_bootstrap/figures',BASE/'retrospective_bootstrap/regime_thresholds/figures']

def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()

def run():
    records=[];paths=[]
    for folder in FOLDERS:
        for png in sorted(folder.glob('*.png')):
            if not png.stem.startswith(('Fig','北京固定阈值')):continue
            files={ext:png.with_suffix('.'+ext) for ext in ['png','pdf','svg','fig']}
            assert all(path.is_file() and path.stat().st_size>1000 for path in files.values()),png
            picture=Image.open(png);dpi=picture.info.get('dpi',(0,0))
            assert all(abs(value-600)<1 for value in dpi),(png,dpi)
            assert abs(picture.width-600*170/25.4)<2,(png,picture.size)
            pages=PdfReader(files['pdf']).pages;assert len(pages)==1
            width_mm=float(pages[0].mediabox.width)/72*25.4
            assert abs(width_mm-170)<.2,(png,width_mm)
            assert ET.parse(files['svg']).getroot().tag.endswith('svg')
            assert files['fig'].read_bytes().startswith(b'MATLAB'),png
            ink=ImageOps.grayscale(picture).point(lambda v:255 if v<245 else 0)
            bbox=ink.getbbox();assert bbox is not None
            margins=[bbox[0],bbox[1],picture.width-bbox[2],picture.height-bbox[3]]
            fonts=[]
            resources=pages[0].get('/Resources',{}).get_object()
            for ref in resources.get('/Font',{}).get_object().values():
                fonts.append(str(ref.get_object().get('/BaseFont','')))
            records.append({'stem':png.stem,'folder':str(folder),'pixels':picture.size,'DPI':dpi,
                'PDF_width_mm':width_mm,'nonwhite_margins_px':margins,'PDF_fonts':fonts,
                'native_files':{key:str(value) for key,value in files.items()},
                'sha256':{key:sha(value) for key,value in files.items()},
                'artifact_checks_passed':True,'visual_review':'pending'})
            paths.append(png);picture.close()
    assert len(records)>=25,('Expected the full final figure set',len(records))
    for start in range(0,len(paths),4):
        selected=paths[start:start+4];thumbs=[]
        for i,path in enumerate(selected,start+1):
            im=Image.open(path).convert('RGB');im.thumbnail((1150,1550),Image.Resampling.LANCZOS)
            canvas=Image.new('RGB',(1180,1620),'white');canvas.paste(im,((1180-im.width)//2,48))
            ImageDraw.Draw(canvas).text((15,12),f'{i:02d}: {path.parent.name} / native figure',fill='black')
            thumbs.append(canvas);im.close()
        sheet=Image.new('RGB',(2360,3240),'white')
        for k,thumb in enumerate(thumbs):sheet.paste(thumb,((k%2)*1180,(k//2)*1620))
        sheet.save(QA/f'overview_{start//4+1:02d}.png')
    report={'status':'artifact_checks_passed_visual_review_pending','figure_count':len(records),
        'native_artifact_count':4*len(records),'all_figures':records}
    (QA/'final_figures_manifest.json').write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    (QA/'figure_index.tsv').write_text('\n'.join(f'{i+1:02d}\t{r["folder"]}\t{r["stem"]}' for i,r in enumerate(records))+'\n',encoding='utf-8')
    print(json.dumps({'figures':len(records),'native_files':4*len(records),
        'small_margin_flags':[r['stem'] for r in records if min(r['nonwhite_margins_px'])<8]},ensure_ascii=False),flush=True)

if __name__=='__main__':run()
