# Style adapted from TingxiYu/academic-figure-skill (Apache-2.0).
# The accompanying license applies to the third-party plotting baseline.
# Modified to accept local summaries by panel and calculate labels at run time.
"""Main display templates. All estimates come from external summaries."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.patches import Rectangle
from _plot import (
    BLUE, COHORTS, COLS, DIM, H, INK, MARKS, MUT, OCHRE, PALE, PURPLE, RED,
    RULE, SEQUENTIAL, TEAL, W, arrow, axis, cal_axes, chart, export, fmt, head,
    key, linepoints, paper, rect, run, seg, single, spot, subset, tab, txt,
    whisk, ypair, yr,
)


def pictogram(f,x,y,stairs,col):
    # Original vector pictograms. These two states illustrate a transition.
    def path(points,c,width):
        f.p.plot([x+i for i,j in points],[y+j for i,j in points],c=c,lw=width,solid_joinstyle='round',solid_capstyle='round')
    if stairs:
        path([(-8,7),(-2.7,7),(-2.7,4.7),(3.1,4.7),(3.1,2.4),(8.2,2.4)],DIM,.9)
        spot(f,x+.6,y-6.35,1.48,col)
        path([(.05,-3.82),(-1.45,.05)],col,3.65)
        path([(-.25,-3.65),(-3.4,-2),(-4.65,.65)],col,1.4)
        path([(.15,-3.55),(2.3,-1.55),(4.95,-3.54)],col,1.55)
        path([(-1.5,0),(-3.4,3.5),(-5.65,6.42),(-4.25,6.42)],col,2.05)
        path([(-1.18,.2),(2.0,-.6),(3.75,1.94),(5.15,1.94)],col,2.05)
    else:
        path([(-6.2,-1.7),(-5.7,2.45),(.3,2.45)],DIM,1.05)
        for dx in [-5.3,-.25]:path([(dx,2.45),(dx-.3,7.1)],DIM,.92)
        spot(f,x+1.47,y-6.14,1.48,col)
        path([(.6,-3.85),(-1.7,.36)],col,3.7)
        path([(.75,-3.56),(3.07,-1.8),(5.96,-1.03)],col,1.5)
        path([(-1.58,.35),(2.45,1.08),(3.67,6.59),(5.32,6.59)],col,2.03)
        path([(-1.63,.52),(1.4,2.25),(.92,6.6),(2.27,6.6)],col,1.85)
        path([(1.3,7.24),(6.4,7.24)],DIM,.7)
        arrow(f,x-5.1,y-2.8,x-3.25,y-6.65,col)


def fig1():
    f=paper(168)
    head(f,1.2,3.2,'a','From two assessments to a probability distribution for future function')
    for x,w,c,cap in [(2,51,BLUE,'Assess nine activities'),(61,53,TEAL,'Estimate profile probabilities'),(122,59,PURPLE,'Evaluate three outcomes')]:
        seg(f,x,8,x+w,8,c,1.0)
        txt(f,x,12.1,cap,7.65,True)
    pictogram(f,13.2,24.9,True,BLUE);pictogram(f,41.4,24.9,False,RED)
    arrow(f,23.6,25,31.9,25)
    for x,t in [(13.2,'Baseline'),(41.4,'Follow-up')]:
        txt(f,x,36.45,t,7.2,True,ha='center')
    txt(f,27.5,45,'Record difficulty by activity',7,ha='center')
    txt(f,27.5,51,'Compare activity profiles',7.1,True,ha='center')
    arrow(f,53.3,27.6,59.2,27.6);arrow(f,114,27.6,119.9,27.6)
    # Order follows the numbered items in Fig. 2a.
    theta=np.deg2rad(np.arange(9)*40-90)
    pos=np.column_stack([87.4+14.25*np.cos(theta),26.12+9.04*np.sin(theta)])
    top=subset('edges',h=3).copy()
    top=top.loc[top.edge_coefficient.abs().nlargest(12).index]
    for r in top.itertuples():
        seg(f,*pos[r.item_A-1],*pos[r.item_B-1],TEAL if r.edge_coefficient >= 0 else RED,.52+.33*np.log1p(abs(r.edge_coefficient)))
    for j,(x,y) in enumerate(pos):
        spot(f,x,y,1.87,'white',TEAL,.8,zorder=3)
        txt(f,x,y+.04,j+1,6.25,True,TEAL,'center',zorder=4)
    txt(f,87.4,40.1,'Conditional Ising model',7.25,True,ha='center')
    txt(f,87.4,44.65,'One model per follow-up interval',6.9,ha='center')
    txt(f,87.4,48.9,'512 possible follow-up profiles',6.9,ha='center')
    txt(f,87.4,53.4,'H = −Σ p ln(p) / ln(512)',7.4,True,TEAL,'center')
    for j,(cap,defn,col) in enumerate([('Activity profile','Surprisal of the observed profile',BLUE),('Activity turnover','Mean squared error for turnover',TEAL),('New self-care difficulty','Brier score for incident difficulty',RED)]):
        y=19.1+j*13.45
        seg(f,122.4,y-1.45,122.4,y+6.15,col,1.9)
        txt(f,125.15,y,cap,7.5,True,col)
        txt(f,125.15,y+4.7,defn,6.85)
    seg(f,1.5,58.2,181.5,58.2)
    head(f,1.2,63.1,'b','Three-year forecasts with one limitation')
    head(f,86.2,63.1,'c','Survey periods and validation samples in CHARLS')
    # A tabular key distinguishes entropy from the expected number of changes.
    txt(f,3.3,70,'Baseline difficulty',6.8,True,DIM)
    txt(f,51.5,70,'Entropy',6.8,True,DIM,'right')
    txt(f,80.2,70,'Expected changes',6.8,True,DIM,'right')
    a=axis(f,13.6,84.4,65.7,28.8)
    for i,(grp,short,c,m) in enumerate([('Jogging only','Jogging only',BLUE,'o'),('Rising from a chair only','Chair rise only',RED,'s')]):
        z=subset('profiles',baseline_label=grp).sort_values('rank')
        linepoints(a,z['rank'],z.predicted_probability*100,c,m,3.1,1,i==0)
        yy=74.8+i*4.65
        key(f,5.6,yy,c,m,short,i==0,True)
        txt(f,51.5,yy,fmt(z.entropy.iloc[0]),7.1,True,c,'right')
        txt(f,80.2,yy,fmt(z.expected_turnover.iloc[0],2),7.1,False,INK,'right')
    a.set(xlim=(.7,10.25),ylim=(0,41),xticks=range(1,11),yticks=[0,10,20,30,40],xlabel='Rank of the follow-up profile',ylabel='Predicted probability (%)')
    txt(f,91.4,69.9,'Separate development and validation communities',7.05,c=DIM)
    xx=lambda y:119+(y-2008)*4.77
    for year in [2008,2011,2013,2015,2018,2020]:
        x=xx(year);seg(f,x,74,x,116.8,'#DAE2E7',.4);txt(f,x,120.25,year,6.75,ha='center')
    for j,(s,e,nam) in enumerate([(2011,2013,'2 years'),(2015,2018,'3 years'),(2011,2015,'4 years'),(2013,2018,'5 years'),(2011,2018,'7 years'),
                        (2013,2015,'Later, 2 years'),(2008,2012,'Pilot, 4 years'),(2013,2015,'ADL, 2 years'),(2018,2020,'ADL, 2 years'),(2015,2020,'ADL, 5 years')]):
        c=BLUE if j<5 else TEAL if j<7 else RED
        yy=75.35+4.13*j+(j>=5)*1.55+(j>=7)*1.55
        if j in (5,7):seg(f,91.4,yy-2.9,180,yy-2.9)
        txt(f,91.4,yy,nam,6.7,c=INK)
        seg(f,xx(s),yy,xx(e),yy,c,1.15)
        spot(f,xx(s),yy,.75,'white',c,.82,zorder=4)
        f.p.plot(xx(e),yy,marker='o' if j<5 else 'D' if j<7 else 's',color=c,ms=3.45,mew=.4,zorder=3)
        if e==2012:txt(f,xx(e)+2.5,yy,2012,6.15,c=TEAL)
    seg(f,1.5,126.3,181.5,126.3)
    head(f,1.2,131,'d','External validation and separate cohort comparisons')
    txt(f,2.4,138.6,'Refit the model in CHARLS',7.5,True)
    for j,line in enumerate(['Adults aged 50 years or older','Six shared physical activities','64 possible follow-up profiles']):txt(f,2.4,145.1+j*5.95,line,7.05)
    arrow(f,40,151,46,151)
    txt(f,49,138.6,'Apply the fixed model at two years',7.5,True)
    for j,(key1,name) in enumerate([('HRS','United States'),('ELSA','England'),('SHARE','Europe and Israel'),('MHAS','Mexico')]):
        y=144+j*4.8
        n=single('external',cohort=key1,endpoint='turnover').n
        txt(f,49,y,key1,7,True,BLUE);txt(f,66,y,name,7);txt(f,114,y,f'{n:,}',7,False,ha='right')
    seg(f,49,160.5,114,160.5)
    total=sum(single('external',cohort=k,endpoint='turnover').n for k in COHORTS[1:])
    txt(f,49,164.2,'Total participants',7,True)
    txt(f,114,164.2,f'{int(total):,}',7,True,ha='right')
    seg(f,120,136.5,120,165.4)
    txt(f,125,138.6,'Separate comparisons',7.5,True)
    for j,(key1,defn) in enumerate([('KLoSA, South Korea','Help with four self-care activities'),('LASI, India','Five-activity diversity at one visit')]):
        y=145+j*12.3
        txt(f,125,y,key1,7.05,True,TEAL);txt(f,125,y+4.65,defn,6.9)
    export(f,1)


def fig2():
    f=paper(151)
    head(f,1.2,3.3,'a','Conditional associations between follow-up activities')
    txt(f,181,3.5,'Numbers identify the same activities on both axes.',6.8,c=DIM,ha='right')
    labels=['Jog 1 km','Walk 1 km','Walk 100 m','Rise from a chair','Climb stairs','Stoop or kneel','Reach up','Lift or carry','Pick up a coin']
    weights=tab('edges').edge_coefficient.to_numpy()
    if not np.isfinite(weights).all():
        raise ValueError('Use finite pairwise coefficients.')
    span=float(np.max(np.abs(weights))) or 1.
    signed=bool(np.any(weights<0))
    norm=SymLogNorm(linthresh=span/20,linscale=.65,vmin=-span if signed else 0,vmax=span)
    cm=LinearSegmentedColormap.from_list('strength',[RED,'white',BLUE] if signed else SEQUENTIAL)
    start=26.8;step=31.9;w=26.45
    for k,(h,c) in enumerate(zip(H,COLS)):
        xx=start+k*step;mid=xx+w/2
        txt(f,mid,10.15,f'{h} years',7.6,True,c,'center')
        a=axis(f,xx,14.25,w,w)
        u=np.full((9,9),np.nan)
        for r in subset('edges',h=h).itertuples():u[r.item_A-1,r.item_B-1]=u[r.item_B-1,r.item_A-1]=r.edge_coefficient
        mesh=a.pcolormesh(np.arange(10),np.arange(10),u,norm=norm,cmap=cm,lw=.26,edgecolors='white',shading='flat')
        a.set(xlim=(0,9),ylim=(9,0),xticks=np.arange(9)+.5,xticklabels=list(range(1,10)),yticks=[])
        a.tick_params(length=0,labelsize=6.1,pad=1.6)
        a.spines[:].set_visible(False)
        if k==0:
            for j,label in enumerate(labels):
                txt(f,1.55,14.25+w*(j+.5)/9,j+1,6.05,True,MUT)
                txt(f,5,14.25+w*(j+.5)/9,label,6.2)
    txt(f,2,49.4,'Pairwise coefficient',6.9,True,DIM)
    ticks=[-span,-span/10,0,span/10,span] if signed else [0,span/40,span/10,span]
    cb=f.colorbar(mesh,cax=axis(f,27,48.2,60,2.45),orientation='horizontal',ticks=ticks)
    cb.solids.set_rasterized(False)
    cb.ax.minorticks_off()
    cb.ax.set_xticks(ticks,labels=[f'{t:.2g}' for t in ticks])
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=1.65,pad=1,labelsize=6.1)
    txt(f,96,49.7,'Red indicates negative coefficients.' if signed else 'Darker blue indicates larger coefficients.',6.95,c=DIM)
    seg(f,1.6,57.2,181.4,57.2)
    head(f,1.2,61.9,'b','Functional entropy by baseline difficulty count')
    txt(f,181,62.2,'Points show medians. Lines span the 10th to 90th percentiles.',6.8,c=DIM,ha='right')
    head(f,1.2,107.25,'c','Predicted entropy and observed surprisal')
    seg(f,131,107.48,138,107.48,MUT,.74,ls=(0,(3.3,2.4)))
    txt(f,140.1,107.48,'Equal values',6.8,c=DIM)
    for k,(h,c,m) in enumerate(zip(H,COLS,MARKS)):
        xx=start+k*step; mid=xx+w/2
        z=subset('within_score',h=h).sort_values('score')
        o=subset('uncertainty',h=h).sort_values('bin')
        txt(f,mid,68.1,f'{h} years',7.25,True,c,'center')
        a=axis(f,xx,72,w,20.3)
        a.vlines(z.score,z.p10,z.p90,color=c,lw=.9)
        a.plot(z.score,z['median'],ls='none',marker=m,ms=2.95,mew=.35,mfc=c,mec=c)
        a.set(xticks=range(10),xlim=(-.5,9.5),yticks=[.4,.5,.6,.7],ylim=(.36,.715))
        a.tick_params(labelsize=6.25,length=1.8,pad=1.5)
        if k:a.tick_params(labelleft=False)
        else:a.set_ylabel('Entropy')
        txt(f,mid,113.6,f'{h} years',7.25,True,c,'center')
        d=axis(f,xx,117,w,w)
        d.plot([.30,.72],[.30,.72],lw=.7,ls=(0,(3,2.5)),color=MUT)
        linepoints(d,o.H,o.observed_surprisal,c,m,3.3,.96)
        d.set(xlim=(.3,.72),ylim=(.3,.72),xticks=[.3,.4,.5,.6,.7],yticks=[.3,.4,.5,.6,.7])
        d.tick_params(labelsize=6.25,length=1.8,pad=1.5)
        if k:d.tick_params(labelleft=False)
        else:d.set_ylabel('Mean surprisal')
    txt(f,103.8,100.15,'Number of activities with baseline difficulty',7.25,ha='center')
    seg(f,1.6,103.55,181.4,103.55)
    txt(f,103.8,149.05,'Mean predicted entropy',7.25,ha='center')
    export(f,2)


def fig3():
    f=paper(166)
    n=tab('national').sort_values(['h','year'])
    # Signed changes share one horizontal scale in a–c. Small CI endpoints retain 4 decimals.
    x=73;w=61
    head(f,1.2,3.4,'a','Activity turnover in the national validation samples')
    txt(f,181,3.6,'Positive values favor the model with entropy.',6.9,c=DIM,ha='right')
    for xh,cap,ha in [(2,'Follow-up','left'),(17,'Design','left'),(43.4,'Survey years','center'),(65,'n','right'),(103.5,'MSE reduction (activities²)','center'),(161,'Estimate (95% CI)','center')]:
        txt(f,xh,10,cap,6.85,True,DIM,ha)
    seg(f,1.6,12.9,181.4,12.9)
    def section(yy,ht,ls):
        a=chart(f,x,yy,w,ht,len(ls),(-.006,.0625),[0,.02,.04,.06])
        for i,(h,name,period,n1,val,lo,hi,c,m,fill) in enumerate(ls):
            y=yr(yy,ht,len(ls),i)
            txt(f,2.2,y,f'{h} years',6.95)
            txt(f,17,y,name,6.85)
            txt(f,43.4,y,period,6.85,ha='center')
            txt(f,65,y,f'{n1:,}',6.95,ha='right')
            whisk(a,i,val,lo,hi,c,m,fill,3.85,1.08)
            txt(f,181,y,f'{fmt(val,4)} ({fmt(lo,4)}, {fmt(hi,4)})',6.95,ha='right')
            if i and ls[i-1][0]!=h and len(ls)<6:
                seg(f,2,y-ht/(len(ls)*2),181,y-ht/(len(ls)*2),RULE,.4)
        return a
    ls=[]
    for r in n.itertuples():
        later=r.h==2 and r.year==2013
        ls.append((r.h,'Later' if later else 'Geographic',ypair(r.year,r.endyear),r.n,r.gain,r.lo,r.hi,TEAL if later else BLUE,'D' if later else 'o',True))
    section(13.8,30,ls)
    seg(f,1.6,50.45,181.4,50.45)
    head(f,1.2,54.85,'b','Replication over the same interval in a different survey period')
    txt(f,181,55.1,'The four-year models use three severity levels.',6.8,c=DIM,ha='right')
    ls2=ls[:2]
    for r in tab('pilot').itertuples():
        national=r.validation=='national_holdout'
        full=r.training=='all_development'
        ls2.append((4,'Geographic' if national else 'Pilot' if full else 'Pilot¹','2011–2015' if national else '2008–2012',
            r.n,r.gain,r.lower,r.upper,BLUE if national else RED,'o' if national else 's',full))
    section(59.3,25,ls2)
    txt(f,2.25,88.4,'¹ Zhejiang and Gansu were excluded from model development.',6.65,c=DIM)
    seg(f,1.6,92.1,181.4,92.1)
    head(f,1.2,96.55,'c','Prediction with the target survey pair withheld')
    key(f,125,96.8,BLUE,'o','Direct fit')
    key(f,148.2,96.8,PURPLE,'D','Withheld pair')
    ls3=[]
    for h in (3,5):
        for nm,ds,col,m in [('Direct','national',BLUE,'o'),('Withheld','withheld',PURPLE,'D')]:
            r=single(ds,h=h)
            ls3.append((h,nm,ypair(r.year,r.endyear),int(r.n),r.gain,r.lo,r.hi,col,m,True))
    section(101.3,20,ls3)
    seg(f,1.6,128,181.4,128)
    head(f,1.2,132.15,'d','Relative reduction in MSE compared with the reference model (%)')
    g=np.array([100*(n.M0_mse-n[f'M{j}_mse'])/n.M0_mse for j in range(1,5)])
    if not np.isfinite(g).all():
        raise ValueError('Use nonzero reference errors and finite model errors.')
    vmax=float(np.max(np.abs(g))) or 1.
    neg=LinearSegmentedColormap.from_list('negative_gain',['white',RED])
    x0=45;cw=22.72;ch=5.5;y0=141.9
    cmap=LinearSegmentedColormap.from_list('gain',SEQUENTIAL)
    for i,r in enumerate(n.itertuples()):
        txt(f,x0+cw*(i+.5),138.2,f'{r.h} y, {r.year}–{str(r.endyear)[-2:]}',6.75,True,DIM,'center')
    for i,lab in enumerate(['Functional entropy','Nine activity grades','Expected turnover','Expected turnover and entropy']):
        txt(f,2.2,y0+(i+.5)*ch,lab,6.95)
        for j,v in enumerate(g[i]):
            rect(f,x0+j*cw,y0+i*ch,cw-.32,ch-.26,(neg if v<0 else cmap)(abs(v)/vmax))
            txt(f,x0+(j+.5)*cw,y0+(i+.5)*ch-.1,fmt(v,1),7.3,True,'white' if abs(v)/vmax >= .7 else INK,'center')
    export(f,3)


def fig4():
    f=paper(164)
    head(f,1.2,3.25,'a','Turnover prediction within subgroups')
    head(f,93.3,3.25,'b','Differences in prediction gains between groups')
    for x,c,m,label,fill in [(23,OCHRE,'^','National, 4 years',True),(61,RED,'D','National, 5 years',True),(99,PURPLE,'v','National, 7 years',True),(137,INK,'s','Pilot, 4 years',False)]:
        key(f,x,10.3,c,m,label,fill)
    top=15;ht=58.5
    a=chart(f,32,top,55.8,ht,9,(-.06,.204),[-.05,0,.05,.10,.15,.20],'MSE reduction (activities²)',6.6)
    b=chart(f,125.7,top,55.1,ht,5,(-.08,.269),[-.05,0,.05,.10,.15,.20,.25],'Difference in MSE reduction (activities²)',6.5)
    lev=[('Women','Women'),('Men','Men'),('45–59','45–59 years'),('60–74','60–74 years'),('75+','≥75 years'),('Urban','Urban'),('Rural','Rural'),('1–2','1–2 difficulties'),('3–8','3–8 difficulties')]
    contrasts=[('Men','Men vs. women'),('60–74','60–74 vs. 45–59 years'),('75+','≥75 vs. 45–59 years'),('Rural','Rural vs. urban'),('3–8','3–8 vs. 1–2 difficulties')]
    for i,(group,caption) in enumerate(lev):
        txt(f,2.4,yr(top,ht,9,i),caption,7.1)
        for j,h in enumerate([4,5,7]):
            r=single('subgroups',h=h,level=group)
            whisk(a,i+(j-1)*.275,r.gain,r.lo,r.hi,COLS[j+2],MARKS[j+2],True,3.3,.9)
    for cut in [2,5,7]:
        y=top+cut*ht/9
        seg(f,2,y,87.8,y)
    for i,(group,caption) in enumerate(contrasts):
        txt(f,94.2,yr(top,ht,5,i),caption,6.95)
        for j,h in enumerate([4,5,7]):
            r=single('contrasts',h=h,level=group)
            whisk(b,i+(j-(1.5 if i<3 else 1))*.205,r['diff'],r.lo,r.hi,COLS[j+2],MARKS[j+2],True,3.5,.98)
        if i<3:
            r=single('pilot_contrasts',level=['male','60-74','75+'][i])
            whisk(b,i+1.5*.205,r['diff'],r.diff_lower,r.diff_upper,INK,'s',False,3.55,.93)
    for cut in [1,3,4]:
        y=top+cut*ht/5
        seg(f,94,y,181,y)
    seg(f,1.6,86.3,181.4,86.3)
    head(f,1.2,91,'c','Prediction of new self-care difficulty')
    head(f,97.5,91,'d','Calibration in later survey periods')
    key(f,4.4,98.3,BLUE,'o','Same period, held-out communities')
    key(f,59.6,98.3,TEAL,'s','Later period')
    y0=107.6;hgt=43.4
    c=chart(f,44.8,y0,48,hgt,8,(-.27,.5),[-.2,0,.2,.4],'Brier score reduction (×1,000)',6.7,True,1)
    txt(f,2.2,104,'Years',6.6,True,DIM)
    txt(f,12.5,104,'Survey period',6.6,True,DIM)
    txt(f,41.3,104,'Events / n',6.6,True,DIM,'right')
    seg(f,2,106.65,92.8,106.65)
    for i,r in enumerate(tab('clinical').sort_values(['h','start_year']).itertuples()):
        y=yr(y0,hgt,8,i)
        later=r.stage=='different_wavepair'
        txt(f,5.1,y,r.h,7.05,ha='center')
        txt(f,12.6,y,ypair(r.start_year,r.end_year),6.8)
        txt(f,41.3,y,f'{r.events:,} / {r.n:,}',6.8,ha='right')
        whisk(c,i,r.brier_gain*1000,r.lower95*1000,r.upper95*1000,TEAL if later else BLUE,'s' if later else 'o',True,3.6)
    for cut in [3,4,5,7]:
        y=y0+cut*hgt/8
        seg(f,2.2,y,92.8,y,RULE,.4)
    d=axis(f,122.5,100.8,50.2,50.2)
    cal_axes(d,60,[0,10,20,30,40,50,60])
    for i,(p1,p2,col,m) in enumerate([(2013,2015,BLUE,'o'),(2018,2020,TEAL,'s'),(2015,2020,RED,'^')]):
        z=subset('clinical_calibration',start_year=p1,end_year=p2).sort_values('predicted')
        linepoints(d,100*z.predicted,100*z.observed,col,m,3.1,.9,i==0)
        key(f,105.6+i*26.3,97,col,m,ypair(p1,p2),i==0,True,6.8)
    export(f,4)


def fig5():
    f=paper(143)
    # One row per cohort across all three endpoints. Labels above points report the estimate.
    head(f,1.2,3.25,'a','Observed profile uncertainty')
    head(f,66.4,3.25,'b','Activity turnover')
    head(f,125,3.25,'c','New self-care difficulty')
    y0=13.3;hh=43.8
    specs=[(23,38.35,(-.026,.475),[0,.2,.4],'Difference in surprisal',BLUE,1),
           (68.35,49,(-.043,.043),[-.04,-.02,0,.02,.04],'MSE reduction (activities²)',TEAL,2),
           (127.6,52.6,(-.52,.52),[-.4,-.2,0,.2,.4],'Brier score reduction (×1,000)',RED,1)]
    for i,name in enumerate(COHORTS):
        y=yr(y0,hh,5,i)
        if i==0:rect(f,1.8,y0,179.4,hh/5,PALE)
        if i>0:seg(f,1.8,y0+hh*i/5,181.2,y0+hh*i/5,RULE,.4)
        txt(f,2.5,y,name,7.15,i==0)
    for j,(x,w,lim,ticks,xlab,col,digits) in enumerate(specs):
        a=chart(f,x,y0,w,hh,5,lim,ticks,xlab,6.7,True,digits)
        txt(f,x+w/2,9.6,['Highest vs. lowest entropy','Reduction in squared error','Reduction in Brier score'][j],6.85,c=DIM,ha='center')
        for i,name in enumerate(COHORTS):
            if j==0:
                r=single('profile_gap',cohort=name)
                val,lo,hi=r.surprisal_gap,r.gap_lo,r.gap_hi
            else:
                r=single('external',cohort=name,endpoint='turnover' if j==1 else 'selfcare')
                val,lo,hi=np.array([r.gain,r.lo,r.hi])*(1000 if j==2 else 1)
            whisk(a,i+.15,val,lo,hi,col,'D' if i==0 else 'o',i>0,3.95,1.16)
            anchor=max(lim[0]+.103*(lim[1]-lim[0]),min(val,lim[1]-.097*(lim[1]-lim[0])))
            a.text(anchor,i-.205,fmt(val,3),ha='center',va='center',fontsize=6.6,color=col,weight='bold',zorder=6,
                   bbox=dict(facecolor=PALE if i==0 else 'white',edgecolor='none',pad=.24))
    key(f,16,72.15,INK,'D','Later CHARLS sample',False)
    key(f,51,72.15,INK,'o','External cohort')
    txt(f,85,72.15,'In b and c, values above zero favor the model with entropy.',6.95,c=DIM)
    seg(f,1.6,77.1,181.4,77.1)
    head(f,1.2,81.8,'d','Diversity of five-activity profiles')
    head(f,96,81.8,'e','Self-care risk calibration in SHARE')
    txt(f,2,89,'Cohort',6.75,True,DIM)
    txt(f,27,89,'n',6.75,True,DIM,'right')
    txt(f,52.25,89,'Group entropy',6.75,True,DIM,'center')
    txt(f,89.8,89,'Estimate',6.75,True,DIM,'right')
    seg(f,1.85,91.8,90,91.8)
    a=chart(f,32.2,92.8,40.4,37.6,6,(.433,.637),[.45,.5,.55,.6],'Standardized group entropy',6.7,False)
    for j,name in enumerate(COHORTS+['LASI']):
        r=single('diversity',cohort=name)
        ypos=yr(92.8,37.6,6,j)
        txt(f,2,ypos,name,7.1,j==0)
        txt(f,27,ypos,f'{r.n:,}',7,ha='right')
        txt(f,89.8,ypos,fmt(r.entropy),7.15,True,BLUE,'right')
        whisk(a,j,r.entropy,r.entropy_lo,r.entropy_hi,BLUE,'o',j!=0,3.9,1.15)
    b=axis(f,115,86.9,43.5,43.5)
    cal_axes(b,36,[0,10,20,30])
    z=tab('share').sort_values('prediction')
    linepoints(b,100*z.prediction,100*z.outcome,RED,'o',3.9,1.18)
    end=z.iloc[-1]
    x=100*end.prediction;y=100*end.outcome
    b.plot([x,x],[y,x],color=MUT,ls=(0,(2.5,2.5)),lw=.72,zorder=0)
    for t,v,cap,col in [(x,x,'Predicted',DIM),(y,y,'Observed',RED)]:
        yy=130.4-t/36*43.5
        seg(f,115+x/36*43.5+1.55,yy,160,yy,col,.6)
        txt(f,161.6,yy-1.9,cap,6.7,False,col)
        txt(f,161.6,yy+1.95,f'{v:.1f}%',7.65,True,col)
    export(f,5)


if __name__ == "__main__":
    run(
        {1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5},
        {
            1: ("edges", "profiles", "external"),
            2: ("edges", "within_score", "uncertainty"),
            3: ("national", "pilot", "withheld"),
            4: ("subgroups", "contrasts", "pilot_contrasts", "clinical", "clinical_calibration"),
            5: ("profile_gap", "external", "diversity", "share"),
        },
        "Render main figures from local aggregate tables.",
    )
