"""Keep the VTK viewer's legend and controls outside its replaceable canvas."""
from pathlib import Path
import argparse
import re

def format_page(page,tag):
    raw,overlay=page.rsplit('<div style="position:fixed;inset:0;pointer-events:none;',1)
    caption=overlay.split('19px)">',1)[1].split('</b><br>')
    note=caption[1].split('<br>')[0]
    keys=overlay.split('border-radius:6px">')[-1].split('<br>')[0]
    credit=overlay.split('virtual gap. ')[1].split('</div>')[0]
    assert ('90% limits' in keys and 'SD-JEPA' in keys) or (tag=='fence' and 'rock' in keys)
    raw=raw.replace('VTK.js | Example - OfflineLocalView','SD-JEPA  /  '+tag+'  /  PyVista')
    raw=re.sub(r'https://kitware.github.io/vtk-js/icon/favicon-[^ /]+?\.png','data:,',raw)
    raw=raw.replace('var Hs=lh.extractURLParameters();','var Hs={};')
    raw=raw.replace('<head>',"""<head>
    <meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline' 'unsafe-eval' blob:; img-src data: blob:; worker-src blob:; connect-src data: blob:">
    <style>
    *{box-sizing:border-box}body{display:grid;grid-template-columns:minmax(0,1fr);width:100vw;grid-template-rows:auto minmax(220px,1fr) auto;color:#193648;background:#f4f8fa}
    header,footer{padding:16px 3.6%;background:white;font:14px/1.6 system-ui,sans-serif}
    header{display:flex;justify-content:space-between;gap:12px;align-items:center;border-bottom:1px solid #d6e1e5}
    footer{border-top:1px solid #d6e1e5;color:#47667e}h1{font-size:clamp(17px,2vw,25px);line-height:1.24;margin:5px 0}
    small{font-size:11px;color:#007469;font-weight:bold;letter-spacing:.15em}
    .content{min-width:0;position:relative;overflow:hidden;width:100%;height:100%;touch-action:none}
    button{padding:9px 14px;background:#006c60;border:0;color:white;font:bold 13px system-ui;border-radius:6px;white-space:nowrap;cursor:pointer}
    .keys{display:flex;flex-wrap:wrap;color:#193648;font-size:14px;font-weight:550;margin-bottom:5px}.keys b{font-size:17px}
    @media(max-width:700px){body{grid-template-rows:auto minmax(185px,49vw) auto;align-content:center}header,footer,.keys{font-size:11px;padding:10px 12px}.keys{padding:0}button{font-size:11px;padding:8px}small{font-size:9px}}
    </style>""")
    scaffold=f"""<header><div><small>SD-JEPA &nbsp; / &nbsp; PYVISTA</small><h1>{caption[0]}</h1>{note}</div><button id="reset">Reset view</button></header>
    <div class="content" aria-label="Interactive 3D section"></div>
    <footer><div class="keys">{keys}</div>
    Drag to rotate · Scroll or pinch to zoom · Shift + drag to pan<br>
    The green line joins predictions only at hidden holes. Olive lines link ground elevations up to 120 m apart. The shaded grid marks the gap.<br>{credit}</footer>"""
    if tag=='fence':
        scaffold=scaffold.replace('The green line joins predictions only at hidden holes. Olive lines link ground elevations up to 120 m apart. The shaded grid marks the gap.',
            'Cylinders show recorded logs. Colored panels mark agreement, with continuity between holes unverified. Gaps indicate disagreement, missing coverage or distance over 80 m.')
    raw=raw.replace('<body>','<body>'+scaffold)
    raw+="""<script>
    const panel=document.querySelector('.content');
    let original=null;
    function fit(){
      const rw=window.renderWindow, ren=rw?.getRenderers()[0];
      if(!ren || !ren.getActors().length)return false;
      const cam=ren.getActiveCamera();
      if(!original)original=[cam.getPosition().slice(),cam.getFocalPoint().slice(),cam.getViewUp().slice()];
      cam.setPosition(...original[0]);cam.setFocalPoint(...original[1]);cam.setViewUp(...original[2]);
      const b=ren.computeVisiblePropBounds();
      const ratio=panel.clientWidth/Math.max(1,panel.clientHeight);
      rw.getViews()[0].setSize(panel.clientWidth*devicePixelRatio,panel.clientHeight*devicePixelRatio);cam.setParallelProjection(true);cam.setParallelScale((b[1]-b[0])*Math.max(.285,.57/ratio));
      ren.resetCameraClippingRange();rw.render();return true;
    }
    let tries=0;
    const start=setInterval(()=>{if(++tries>120||fit())clearInterval(start)},100);
    document.querySelector('#reset').onclick=fit;
    window.addEventListener('resize',()=>setTimeout(fit,130));
    </script></body></html>"""
    assert re.search(r'const base64Str = "([^"]+)";',raw)[1]==re.search(r'const base64Str = "([^"]+)";',page)[1]
    return raw

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('directory',type=Path)
    parser.add_argument('out',type=Path)
    a=parser.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    for tag in ['KR-01','NO-01','fence']:
        f=tag+'.html'
        (a.out/f).write_text(format_page((a.directory/f).read_text(),tag))
