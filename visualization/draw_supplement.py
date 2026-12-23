# Style adapted from TingxiYu/academic-figure-skill (Apache-2.0).
# The accompanying license applies to the third-party plotting baseline.
# Modified to accept local summaries by panel and calculate labels at run time.
"""Supplementary display templates for externally supplied summaries."""

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm
from matplotlib.patches import Rectangle
from _plot import (
    BLUE, COHORTS, COLS, DIM, H, INK, MARKS, MUT, OCHRE, PALE, PURPLE, RED,
    RULE, SEQUENTIAL, TEAL, W, arrow, axis, cal_axes, chart, export, fmt, head,
    key, linepoints, paper, rect, run, seg, single, spot, subset, tab, txt,
    whisk, ypair, yr,
)


windows=[(2011,2013),(2013,2015),(2015,2018),(2011,2015),(2013,2018),(2011,2018)]
years=[ypair(s,e) for s,e in windows]
short=[f'{str(s)[2:]}–{str(e)[2:]}' for s,e in windows]

def pairs(k,**criteria):return subset(k,**criteria).set_index(['year','endyear']).loc[windows]

def fig2():
    f=paper(100)
    cats=[('observed','Complete profile',BLUE),('death','Confirmed death',RED),
          ('alive_missing_items','Incomplete profile','#EEB04C'),
          ('alive_no_interview','Alive, no interview',TEAL),('unknown','Unknown status','#B4C3CF')]
    for (x,(k,lab,c)) in zip([4,38,72,109,146],cats):
        rect(f,x,94.25,4.1,2.55,c);txt(f,x+5.8,95.5,lab,7.15)
    for j,(label,split) in enumerate([('Development communities','train'),('Held-out communities','test')]):
        x=1.55+j*92
        head(f,x,4.2,'ab'[j],label)
        for dx,cap,ha in [(0,'Survey pair','left'),(40.2,'Follow-up status (%)','center'),(87.3,'Complete / eligible','right')]:
            txt(f,x+dx,12.9,cap,6.85,True,DIM,ha)
        seg(f,x,16.4,x+87.4,16.4)
        a=axis(f,x+16.4,18,44.2,60)
        z=pairs('supp_flow',split=split)
        xx=np.zeros(6)
        for field,_,c in cats:
            v=100*z[field].values/z.eligible.values
            a.barh(range(6),v,left=xx,height=.52,color=c,linewidth=0)
            xx+=v
        assert np.allclose(xx,100)
        a.set(xlim=(0,100),ylim=(5.5,-.5),xticks=[0,25,50,75,100],yticks=[])
        a.spines['left'].set_visible(False)
        for i,r in enumerate(z.itertuples()):
            y=yr(18,60,6,i)
            txt(f,x,y,years[i],7.05)
            txt(f,x+87.25,y,f'{r.observed:,} / {r.eligible:,}',7.05,ha='right')
            a.text(2.2,i,f'{100*r.observed/r.eligible:.1f}%',color='white',va='center',ha='left',fontsize=6.65,weight='bold')
    seg(f,1.6,88.4,181.4,88.4)
    export(f,2)


def fig1():
    f=paper(93)
    head(f,1.55,4.2,'a','Walking and jogging responses')
    head(f,78.2,4.2,'b','Predicted probability of a profile that violates the item order')
    z=tab('supp_hierarchy')
    rect(f,1.5,13,70.1,13,'#E5E5E5')
    for x,cap in [(8.35,'Survey\nyear'),(24.5,'Complete\nprofiles'),(43.2,'Inconsistent\nresponses'),(62.1,'Required\nanswer missing')]:
        txt(f,x,19.55,cap,6.8,True,INK,'center')
    for i,r in enumerate(z.itertuples()):
        y=31.7+11.46*i
        for x,num in zip([8.35,24.5,43.2,62.1],[r.year,r.n,r.violating,r.raw_walking_required_but_missing]):
            txt(f,x,y,str(num) if x==8.35 else f'{num:,}',7.5,False,INK,'center')
        seg(f,1.5,y+5.73,71.6,y+5.73)
    txt(f,1.6,78.1,'The last column uses all survey records in which the',6.85,c=DIM)
    txt(f,1.6,82.45,'walking item required an answer.',6.85,c=DIM)
    a=axis(f,93,21,85,56.7)
    z=pairs('supp_support_mass')
    for j,(v,cap,c,m) in enumerate([('mean','Mean',BLUE,'o'),('p95','95th percentile',TEAL,'s'),('max','Maximum',RED,'^')]):
        key(f,[93.2,115.8,150.3][j],13,c,m,cap,j!=1,True)
        linepoints(a,np.arange(6),100*z[v+'_disallowed_mass'],c,m,4.3,1.12,j!=1)
    a.set(xlim=(-.2,5.2),xticks=range(6),xticklabels=[f'{s}–{str(e)[-2:]}' for s,e in windows],
          ylim=(0,.216),yticks=[0,.05,.10,.15,.20],xlabel='Validation survey pair',ylabel='Assigned probability (%)')
    a.tick_params(labelsize=6.7)
    export(f,1)


def fig9():
    f=paper(127)
    z=tab('supp_group_entropy')
    for i,(name,series) in enumerate([
        ('Group entropy',[('standardized_group_entropy','Standardized',BLUE,'o'),('crude_group_entropy','Crude',MUT,'s')]),
        ('Mean individual entropy',[('mean_personal_H2','Two-year model',BLUE,'o')]),
        ('Baseline difficulty count',[('score_mean','Mean (activities)',TEAL,'o'),('score_variance','Variance (activities²)',OCHRE,'s')])]):
        left=[1.6,64.25,124.7][i]
        head(f,left,4.2,'abc'[i],name)
        a=axis(f,[13.7,75.5,135.5][i],17.5,44,31.8)
        for j,(field,lab,col,m) in enumerate(series):
            key(f,left+4+j*26,11.6,col,m,lab,not j,True,6.45)
            a.plot(z.year,z[field],ls='--' if j else '-',marker=m,mfc='white' if j else col,mec=col,ms=3.6,mew=.85,color=col,lw=1.04)
        a.set(xlim=(2010.5,2018.5),xticks=z.year)
        a.tick_params(labelsize=6.65)
        if i<2:a.set(ylim=(.44,.56),yticks=[.44,.47,.50,.53,.56],ylabel='Normalized entropy')
        else:a.set(ylim=(0,6),yticks=[0,1,2,3,4,5,6],ylabel='Mean or variance')
    seg(f,1.6,58.2,181.4,58.2)
    for i,(ep,title,fac,lim,ticks,axis_lab) in enumerate([
        ('turnover','Mean community turnover',1,(-.012,.008),[-.010,0,.005],'MSE reduction (activities²)'),
        ('incident_ADL_fraction','Incidence of self-care difficulty',1e4,(-12,9),[-10,-5,0,5],'MSE reduction (percentage points²)')]):
        left=1.55+92*i
        head(f,left,63.6,'de'[i],title)
        z=subset('community_prediction',endpoint=ep).sort_values(['h','year'])
        n=len(z)
        for x,cap in [(7.5,'Years'),(26,'Survey pair'),(48.3,'Communities'),(71.8,'Estimate (95% CI)')]:
            txt(f,left+x,71.45,cap,6.35,True,DIM,'center')
        seg(f,left,74.05,left+87.6,74.05)
        a=chart(f,left+56,75,31,39.4,n,lim,ticks,'',6.45,True,3 if i==0 else 0)
        for j,r in enumerate(z.itertuples()):
            yy=yr(75,39.4,n,j)
            for x,s in [(7.5,r.h),(26,ypair(r.year,r.endyear)),(48.3,r.communities)]:
                txt(f,left+x,yy,s,6.9,ha='center')
            whisk(a,j,r.gain*fac,r.lo*fac,r.hi*fac,[TEAL,RED][i],['o','s'][i],True,3.55,.92)
        txt(f,left+67.2,123.6,axis_lab,6.9,ha='center')
    export(f,9)


blue_map=LinearSegmentedColormap.from_list('positive_effect',SEQUENTIAL)
red_map=LinearSegmentedColormap.from_list('negative_effect',['#FDF6F4','#EF9D8A',RED])

def mrk(f,x,y,w,h,v,cap,negative=None,digits=1,fs=7.5):
    if not np.isfinite(v):
        raise ValueError('Supply finite estimates for each cell.')
    ind=abs(v)/(cap if v>=0 else (negative or cap))
    if ind>1:
        raise ValueError('Adjust the display scale to the local range.')
    color=blue_map(float(ind)) if v>=0 else red_map(float(ind))
    rect(f,x+.07,y+.07,w-.25,h-.26,color)
    val=fmt(v,digits)
    if 0<abs(v)<.5*10**(-digits):val=fmt(v,digits+1)
    txt(f,x+w*.5,y+h*.5,val,fs,False,'white' if ind>.682 and v>=0 or ind>.795 and v<0 else INK,'center')

def legend_scale(f,x,y,w,cap,lab,ticks,neg=False):
    delta=w/160
    for k in range(160):
        rect(f,x+delta*k,y,delta+.03,2.4,(red_map if neg else blue_map)(float(k/159)))
    for t in ticks:
        xp=x+w*t/cap;seg(f,xp,y+2.4,xp,y+3.05,DIM,.4)
        txt(f,xp,y+5.18,f'{t:.2g}',6.45,c=DIM,ha='center')
    txt(f,x-3.1,y+1.15,lab,7.05,True,DIM,'right')


def fig3():
    f=paper(105)
    z=tab('node_transitions')
    activities=['Jog 1 km','Walk 1 km','Walk 100 m','Rise from a chair','Climb several flights of stairs','Stoop or kneel','Raise both arms','Lift or carry 5 kg','Pick up a small coin']
    for i,cap in enumerate(activities):txt(f,1.65,20.6+i*8,cap,7.1)
    for j,s in enumerate(['onset','recovery']):
        xx=37.5+j*73.6
        head(f,xx,4.25,'ab'[j],['New difficulty (%)','Resolved difficulty (%)'][j])
        z['value']=100*z[s+'_num']/z[s+'_den']
        v=z.pivot(index='node',columns=['year','endyear'],values='value').loc[range(9),windows].to_numpy()
        cw=11.6
        for k,cap in enumerate(short):txt(f,xx+(k+.5)*cw,12.1,cap,7.25,True,DIM,'center')
        for k,r in enumerate(v):
            for l,val in enumerate(r):mrk(f,xx+cw*l,16.6+k*8,cw,8,val,100,digits=1,fs=7.45)
    legend_scale(f,72,95.2,63,100,'Participants (%)',[0,20,40,60,80,100])
    export(f,3)


def fig6():
    f=paper(94)
    z=tab('cross_window')
    v=z.pivot(index='train_h',columns=['year','endyear'],values='relative_pct').loc[H,windows].to_numpy()
    cap=float(np.max(np.abs(v))) or 1.
    x=31;cw=25.1;ch=10.6;top=20
    txt(f,1.75,5.2,'Model development',7.6,True)
    txt(f,1.75,13.7,'Follow-up interval',7.2,c=DIM)
    txt(f,x+3*cw,5.2,'Validation survey pair',8.35,True,ha='center')
    seg(f,x,9.1,x+6*cw-.1,9.1)
    for i,period in enumerate(years):txt(f,x+(i+.5)*cw,14.5,period,7.35,True,DIM,'center')
    for i,h in enumerate(H):
        y=top+ch*i
        txt(f,1.75,y+ch*.5,f'{h} years',7.7,True)
        for j,(start,end) in enumerate(windows):
            xp=x+cw*j
            mrk(f,xp,y,cw,ch,v[i,j],cap,digits=2,fs=8.1)
            if end-start==h:
                f.p.add_patch(Rectangle((xp+.54,y+.54),cw-1.2,ch-1.2,edgecolor=INK,lw=1.03,fc='none'))
    legend_scale(f,42.7,81.2,63,cap,'Absolute change (%)',[0,cap/2,cap])
    txt(f,118,74.1,'Red indicates higher error.',6.75,c=DIM)
    f.p.add_patch(Rectangle((118,80.85),6.5,3.5,edgecolor=INK,fc='white',lw=.93))
    txt(f,127,82.65,'Same development and validation interval',6.85)
    export(f,6)


def fig7():
    f=paper(128)
    rows=['Baseline scores','Functional entropy','Expected turnover','Age','Sex','Education','Rural residence','Chronic disease count']
    cw=11.33;ch=5.34
    for row,nb in enumerate((7,8)):
        y0=[17.6,73.3][row]
        names=rows if row else [x for x in rows if x!='Expected turnover']
        for i,cap in enumerate(names):
            txt(f,1.6,y0+(i+.5)*ch,cap,6.95,cap=='Functional entropy')
        for col,(variable,title) in enumerate([('incremental_pct','Incremental MSE reduction (%)'),('share_pct','Shapley share of total improvement (%)')]):
            xx=[32.7,113.2][col]
            capx=[32.7,113.2][col]
            head(f,capx,y0-13,'abcd'[row*2+col],title)
            for k,cap in enumerate(short):txt(f,xx+(k+.5)*cw,y0-4.7,cap,6.8,True,DIM,'center')
            z=subset('importance',model_blocks=nb)
            m=z.pivot(index='variable',columns=['year','endyear'],values=variable).loc[names,windows].to_numpy()
            assert m.shape==(nb,6)
            lim=float(np.max(np.abs(m))) or 1.
            for i,r in enumerate(m):
                for j,v in enumerate(r):mrk(f,xx+cw*j,y0+i*ch,cw,ch,v,lim,negative=lim,digits=1 if col else 2,fs=7.05)
    seg(f,1.65,57.7,181.4,57.7)
    txt(f,1.6,7.2,'Without expected\nturnover',7.45,True,DIM)
    txt(f,1.6,63.2,'With expected\nturnover',7.45,True,DIM)
    rect(f,2,121.25,3.2,2.65,red_map(.6));txt(f,7,122.55,'Negative incremental values indicate higher prediction error.',6.85,c=DIM)
    txt(f,181,122.55,'Darker blue indicates a larger positive value within each column of panels.',6.85,c=DIM,ha='right')
    export(f,7)


def fig4():
    f=paper(113)
    analyses=[('primary','Primary analysis'),('balanced_panel','Four-wave panel'),('age50','Age ≥50 years'),('ipw_survivors','Attrition weighting'),('restricted_state_space','Restricted profiles'),('seven_nodes','Seven activities')]
    for j,(s,e) in enumerate(windows):
        row,col=divmod(j,3)
        x=30+col*52.8;y=12+row*55.7
        head(f,x,y-7.5,'abcdef'[j],f'{ypair(s,e)} ({e-s} years)')
        a=chart(f,x,y,45,34,6,(-.006,.067),[0,.02,.04,.06],ticksize=6.8)
        if col==0:rect(f,1.6,y,179.55,34/6,PALE)
        for i,(v,name) in enumerate(analyses):
            r=single('supp_sensitivity',year=s,endyear=e,analysis=v)
            if col==0:txt(f,1.6,yr(y,34,6,i),name,6.95,i==0)
            whisk(a,i,r.gain,r.lower,r.upper,BLUE if i==0 else DIM,'D' if i==0 else 'o',i==0,3.8,.98)
    seg(f,1.6,55.4,181.4,55.4)
    txt(f,105.5,110.25,'MSE reduction (activities²)',7.25,ha='center')
    export(f,4)


def calibration(f,x,y,size,z,percent=False):
    a=axis(f,x,y,size,size)
    cap=60 if percent else 3.5
    factor=100 if percent else 1
    t=[0,10,20,30,40,50,60] if percent else [0,.5,1,1.5,2,2.5,3,3.5]
    a.set(xlim=(0,cap),ylim=(0,cap),xticks=t,yticks=t)
    a.tick_params(labelsize=6.55)
    a.set_aspect('equal')
    a.plot([0,cap],[0,cap],ls=(0,(3.5,2.8)),lw=.8,color=MUT,zorder=0)
    for i,(k,c,m) in enumerate([('M0',OCHRE,'o'),('M1',BLUE,'s')]):
        sub=z[z.model==k].sort_values('bin')
        if sub.empty: raise ValueError(f'No entries for calibration model {k}')
        if sub[['predicted','observed']].min().min()<0 or sub[['predicted','observed']].max().max()*factor>cap:
            raise ValueError('Adjust the calibration scale to the local range.')
        a.plot(factor*sub.predicted,factor*sub.observed,ls='-' if i else (0,(3.5,2.5)),marker=m,ms=3.1 if i else 4.2,lw=.89,
               mec=c,mfc=c if i else 'white',color=c,mew=.8)
    return a

def calkey(f,y):
    seg(f,29,y,36,y,OCHRE,.85,ls=(0,(3.5,2.5)))
    key(f,32.55,y,OCHRE,'o','',False,False)
    txt(f,37.5,y,'Reference model',7.1,c=DIM)
    key(f,68.8,y,BLUE,'s','Reference model with entropy',True,True,7.1)
    seg(f,119.5,y,126.5,y,MUT,.8,ls=(0,(3.5,2.8)))
    txt(f,128.5,y,'Perfect calibration',7.1,c=DIM)

def fig5():
    f=paper(131)
    calkey(f,4.3);seg(f,1.6,9.1,181,9.1)
    for i,train in enumerate(['all_development','exclude_zhejiang_gansu']):
        yy=20.1+i*57.2
        txt(f,2,yy+12,'Model development',7.35,True)
        seg(f,2,yy+16,32,yy+16,BLUE,.83)
        cap='All national\ndevelopment\ncommunities' if i==0 else 'National sample\nexcluding Zhejiang\nand Gansu'
        txt(f,2,yy+24,cap,7.25,c=DIM)
        for j,targ in enumerate(['national_holdout','two_province_pilot']):
            xx=56.75+70.7*j
            head(f,xx-8,yy-5.9,'abcd'[i*2+j],['National holdout, 2011–2015','Two-province pilot, 2008–2012'][j])
            z=subset('pilot_calibration',training=train,validation=targ)
            a=calibration(f,xx,yy,42.5,z)
            if j==0:a.set_ylabel('Observed turnover (activities)')
            if i==1:a.set_xlabel('Predicted turnover (activities)')
    seg(f,1.6,67.8,181,67.8)
    export(f,5)


def fig8():
    f=paper(92)
    calkey(f,4.45);seg(f,1.6,9.1,181.4,9.1)
    for i,((h,s,e),z) in enumerate(tab('clinical_calibration').groupby(['h','start_year','end_year'])):
        xx=12.4+i*60.3
        head(f,xx-2,16.5,'abc'[i],f'{ypair(s,e)} ({h} years)')
        a=calibration(f,xx,23.6,46.1,z,True)
        a.set_xlabel('Predicted risk (%)')
        if i==0:a.set_ylabel('Observed incidence of ADL difficulty (%)')
        txt(f,xx+23.05,86.8,f'{z[z.model=="M0"].n.sum():,} participants',7.25,True,DIM,'center')
    export(f,8)


if __name__ == "__main__":
    run(
        {
            1: fig1, 2: fig2, 3: fig3, 4: fig4, 5: fig5,
            6: fig6, 7: fig7, 8: fig8, 9: fig9,
        },
        {
            1: ("supp_hierarchy", "supp_support_mass"),
            2: ("supp_flow",),
            3: ("node_transitions",),
            4: ("supp_sensitivity",),
            5: ("pilot_calibration",),
            6: ("cross_window",),
            7: ("importance",),
            8: ("clinical_calibration",),
            9: ("supp_group_entropy", "community_prediction"),
        },
        "Render supplementary figures from local aggregate tables.",
    )
