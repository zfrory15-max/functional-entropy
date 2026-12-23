# Style adapted from TingxiYu/academic-figure-skill (Apache-2.0).
# The accompanying license applies to the third-party plotting baseline.
# Modified to accept local summaries by panel and calculate labels at run time.

"""Shared drawing functions and optional, local-only summary loading."""

import argparse
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle, FancyArrowPatch
from matplotlib.ticker import FuncFormatter
from matplotlib.text import Text
import numpy as np
import pandas as pd

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans"],
    "font.size": 8,
    "axes.titlesize": 8,
    "axes.labelsize": 8,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 8,
    "figure.titlesize": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.6,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "legend.frameon": False,
})
CATEGORICAL = ["#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666"]
CATEGORICAL_EXTENDED = [
    "#2166AC", "#B2182B", "#1B7837", "#F1A340", "#762A83", "#666666",
    "#4393C3", "#D6604D", "#5AAE61", "#B35806", "#9970AB", "#999999",
]
DIVERGING   = ["#2166AC", "#F7F7F7", "#B2182B"]
SEQUENTIAL  = ["#F7FBFF", "#6BAED6", "#08306B"]
ACCENT_RED  = "#B2182B"
GREY        = "#999999"
BLACK       = "#222222"
mpl.rcParams.update({
    "pdf.fonttype": 42,         # TrueType font embedding
    "svg.fonttype": "none",     # editable text in SVG
    "savefig.bbox": "tight",    # trim whitespace
    "savefig.dpi": 300,
})
fig_width_mm=183.
W=fig_width_mm
INK='#182633'
DIM='#455969'
MUT='#697C87'
RULE='#C9D5DE'
PALE='#EFF4F8'
BLUE,RED,GREEN,_,PURPLE=CATEGORICAL[:5]
TEAL='#087F78'
OCHRE=CATEGORICAL_EXTENDED[9]
H=[2,3,4,5,7]
COLS=[BLUE,TEAL,OCHRE,RED,PURPLE]
MARKS=['o','s','^','D','v']
COHORTS=['CHARLS','HRS','ELSA','SHARE','MHAS']
mpl.rcParams.update({'axes.edgecolor':DIM,'axes.labelcolor':INK,'text.color':INK,
    'xtick.color':DIM,'ytick.color':DIM,'xtick.major.size':2.6,'ytick.major.size':2.6,
    'xtick.major.pad':2,'ytick.major.pad':2,'axes.labelpad':3.0,'axes.labelsize':7.25,
    'lines.solid_capstyle':'round','lines.solid_joinstyle':'round',
    'svg.hashsalt':'functional-entropy','savefig.facecolor':'white'})

data = {}
OUT = None


def run(figures, inputs, title):
    parser = argparse.ArgumentParser(description=title)
    parser.add_argument("--input", type=Path, required=True, help="Directory of local summary tables")
    parser.add_argument("--output", type=Path, required=True, help="Private output directory")
    parser.add_argument("numbers", type=int, nargs="*", help="Optional figure numbers")
    args = parser.parse_args()
    selected = list(dict.fromkeys(args.numbers)) or sorted(figures)
    if any(i not in figures for i in selected):
        parser.error("Choose from " + ", ".join(map(str, sorted(figures))))
    if args.input.resolve() == args.output.resolve():
        parser.error("Choose a separate output directory.")
    needed = sorted({k for i in selected for k in inputs[i]})
    missing = [k + ".csv" for k in needed if not (args.input / (k + ".csv")).is_file()]
    if missing:
        parser.error("Missing external summaries: " + ", ".join(missing))
    global OUT
    OUT = args.output
    data.clear()
    data.update({k: pd.read_csv(args.input / (k + ".csv")) for k in needed})
    for k, frame in data.items():
        if frame.empty:
            parser.error("Empty summary: " + k + ".csv")
    OUT.mkdir(parents=True, exist_ok=True)
    for i in selected:
        figures[i]()




def tab(k):return data[k].copy()

def subset(k,**criteria):
    df=tab(k)
    for key,val in criteria.items():df=df[df[key]==val]
    return df

def single(k,**criteria):
    df=subset(k,**criteria)
    if len(df) != 1:
        raise ValueError(f"Expected one row in {k} for {criteria}")
    return df.iloc[0]

def paper(height):
    f=plt.figure(figsize=(W/25.4,height/25.4),dpi=300)
    f.h=height
    # The drawing plane uses millimeters, with the origin at top left.
    f.p=f.add_axes([0,0,1,1],xlim=(0,W),ylim=(height,0))
    f.p.set_axis_off()
    return f

def axis(f,x,y,w,h):
    return f.add_axes([x/W,1-(y+h)/f.h,w/W,h/f.h])

def txt(f,x,y,s,size=7.1,b=False,c=INK,ha='left',**kw):
    return f.p.text(x,y,str(s),fontsize=size,weight='bold' if b else 'normal',ha=ha,va='center',color=c,linespacing=1.15,**kw)

def seg(f,x1,y1,x2,y2,c=RULE,lw=.5,**kw):
    f.p.plot([x1,x2],[y1,y2],color=c,lw=lw,**kw)

def rect(f,x,y,w,h,fc=PALE):
    f.p.add_patch(Rectangle((x,y),w,h,fc=fc,ec='none',zorder=-2))

def spot(f,x,y,r,fc,ec='none',lw=.65,**kw):
    f.p.add_patch(Circle((x,y),r,fc=fc,ec=ec,lw=lw,**kw))

def arrow(f,x1,y1,x2,y2,color=DIM):
    f.p.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',lw=.85,mutation_scale=7,color=color,shrinkA=0,shrinkB=0))

def head(f,x,y,l,s):
    txt(f,x,y,l,10.25,True,BLACK)
    txt(f,x+5.15,y+.12,s,8.35,True)

def key(f,x,y,c,m,s,fill=True,link=False,sz=6.9):
    if link:seg(f,x-2.4,y,x+2.4,y,c,.92)
    f.p.plot(x,y,marker=m,mfc=c if fill else 'white',mec=c,mew=.8,ms=3.7,zorder=4)
    txt(f,x+(3.6 if link else 2.5),y,s,sz,c=DIM)

def linepoints(a,x,y,c,m,ms=3.8,lw=1.05,filled=True):
    a.plot(x,y,marker=m,ms=ms,lw=lw,color=c,mec=c,mew=.65,mfc=c if filled else 'white',zorder=3)

def fmt(v,p=3):return f'{v:.{p}f}'.replace('-','−')

def ci(r,n=3):return f'{fmt(r.gain,n)} ({fmt(r.lo,n)}, {fmt(r.hi,n)})'

def ypair(a,b):return f'{int(a)}–{int(b)}'

def chart(f,x,y,w,h,n,lim,ticks,lab='',ticksize=6.8,zero=True,digits=2):
    a=axis(f,x,y,w,h)
    a.patch.set_visible(False)
    a.set(xlim=lim,ylim=(n-.5,-.5),yticks=[],xticks=ticks)
    if lab:a.set_xlabel(lab)
    a.spines['left'].set_visible(False)
    a.tick_params(labelsize=ticksize)
    a.xaxis.set_major_formatter(FuncFormatter(lambda v,j:'0' if abs(v)<1e-6 else fmt(v,digits)))
    if zero:a.axvline(0,ls=(0,(2.7,2.5)),color=MUT,lw=.65,zorder=1)
    return a

def whisk(a,y,v,l,u,c,m='o',fill=True,ms=4,lw=1):
    if not a.get_xlim()[0] <= l <= v <= u <= a.get_xlim()[1]:
        raise ValueError('Check interval ordering and adjust the display axis to the local range.')
    a.plot([l,u],[y,y],lw=lw,color=c,solid_capstyle='round',zorder=2)
    a.plot(v,y,marker=m,ls='none',ms=ms,mfc=c if fill else 'white',mec=c,mew=.82,color=c,zorder=4)

def yr(y,h,n,i):return y+h*(i+.5)/n

def cal_axes(a,maximum,ts):
    a.set(xlim=(0,maximum),ylim=(0,maximum),xticks=ts,yticks=ts,xlabel='Mean predicted risk (%)',ylabel='Observed risk (%)')
    a.plot([0,maximum],[0,maximum],ls=(0,(3.3,2.4)),lw=.75,color=MUT,zorder=0)
    a.set_aspect('equal',adjustable='box')

def export(f,num):
    # Keep outputs in the original common plotting coordinate system.

    f.canvas.draw()
    renderer=f.canvas.get_renderer()
    tlist=[]
    for t in f.findobj(match=Text):
        if not (t.get_visible() and t.get_text().strip()):continue
        bb=t.get_window_extent(renderer)
        if bb.width<1 or bb.height<1:continue
        assert t.get_fontsize()>=5.5,t.get_text()
        if bb.x0<-.2 or bb.x1>f.bbox.x1+.2 or bb.y0<-.2 or bb.y1>f.bbox.y1+.2: print('EDGE',num,t.get_text())
        for lab,bx in tlist:
            if bb.expanded(.98,.86).overlaps(bx.expanded(.98,.86)):print('CHECK',num,lab,'vs',t.get_text())
        tlist.append((t.get_text(),bb))
    with mpl.rc_context({'savefig.bbox':None}):
        f.savefig(OUT/f'Fig{num}.pdf',metadata={'Title':f'Figure {num}','CreationDate':None})
        f.savefig(OUT/f'Fig{num}.svg',metadata={'Title':f'Figure {num}','Date':None})
        f.savefig(OUT/f'Fig{num}.png',dpi=300)
    print('Exported',num,len(tlist),'text objects')
    plt.close(f)
