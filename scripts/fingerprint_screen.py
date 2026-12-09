#!/usr/bin/env python3
"""Phase 2 (b) fingerprint screen: conditioned residual chi2/df of candidate GReaT-trace keys on L3TEI and B2 OOFs.
    uv run python scripts/fingerprint_screen.py   (README 2026-12-09 b)"""
import sys, glob, numpy as np, pandas as pd
sys.path.insert(0,'src')
from dataset import load_competition, RAW_NUM
tr,_,_,y=load_competition()
def oof(rid):
    return pd.read_csv(glob.glob(f'experiments/preds/{rid}/oof_proba_*.csv')[0]).iloc[:,-1].to_numpy()
DEC=['salary_hike_pct','years_at_company','total_working_years','years_since_promotion','overtime_hours_per_week',
     'manager_support_score','burnout_score','engagement_score','work_life_balance_score','last_review_score','perceived_ai_job_risk']
K={}
isint=lambda c:(np.abs(tr[c]-np.round(tr[c]))<1e-9).astype(int)
for c in DEC: K[f'int_{c}']=isint(c).astype(str)
K['n_int']=sum(isint(c) for c in DEC).astype(str)
K['tenth_twy']=np.rint(tr.total_working_years*10)%10
d=tr.age-tr.total_working_years; K['age-twy']=np.round(d,1); K['age-twy==20']=(np.abs(d-20)<1e-9).astype(str)
K['twy-yac']=np.round(tr.total_working_years-tr.years_at_company,1)
K['yac-ysp']=np.round(tr.years_at_company-tr.years_since_promotion,1)
K['sup-eng']=np.rint(tr.manager_support_score*10)-np.rint(tr.engagement_score*10)
K['eng-burn']=np.rint(tr.engagement_score*10)-np.rint(tr.burnout_score*10)
band=pd.cut(tr.total_working_years,[-np.inf,5,10,20,np.inf],labels=False)
K['inc_rank_lvl_band']=(tr.groupby([tr.job_level,band]).monthly_income.rank(pct=True)*20).astype(int).clip(0,19).astype(str)+'|'+tr.job_level.astype(str)
K['inc_rank_lvl']=(tr.groupby('job_level').monthly_income.rank(pct=True)*20).astype(int).clip(0,19).astype(str)+'|'+tr.job_level.astype(str)
K['entry_clock']=((tr.years_at_company<=3)&(tr.num_prior_companies==0)).astype(str)+'|'+(tr.years_since_promotion<=.5).astype(str)
for rid,name in [('7fd9d5cc','L3TEI'),('8817f14d','B2')]:
    p=np.clip(oof(rid),1e-6,1-1e-6); r=y-p; v=p*(1-p)
    print(f'== {name}')
    rows=[]
    for k,key in K.items():
        g=pd.DataFrame({'k':np.asarray(key).astype(str),'r':r,'v':v}).groupby('k').agg(n=('r','size'),s=('r','sum'),var=('v','sum'))
        g=g[g.n>=30]; x=float((g.s**2/g['var']).sum()/len(g)); z=(x-1)/np.sqrt(2/len(g))
        rows.append((k,len(g),x,z))
    for k,n,x,z in sorted(rows,key=lambda t:-t[3]): print(f'  {k:24s} groups {n:5d} chi2/df {x:6.2f} z {z:6.1f}')
