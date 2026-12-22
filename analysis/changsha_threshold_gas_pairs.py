"""Held-out tests of candidate O3-dependent crossings for pairs involving at least one other gas."""
from itertools import combinations
from changsha_threshold_gas_refits import DEST,FACTORS,OUT,TEST_START,np,pd
from changsha_factor_switch import KEY,STATES,OOF,joined

def make_grid(t,k,edges,boot=None,weights=None):
    nb=len(edges)+1; ids=np.searchsorted(edges,t.CO3)
    means=np.full((nb,len(FACTORS)),np.nan);x=np.full(nb,np.nan);n=np.zeros(nb,int);nd=n.copy()
    sims=np.full((100,nb,len(FACTORS)),np.nan) if boot is not None else None
    for j in range(nb):
        mask=(t.state.to_numpy()==k)&(ids==j)
        n[j]=mask.sum();nd[j]=t.loc[mask,'Date'].nunique()
        if n[j]<30 or nd[j]<10:continue
        x[j]=t.loc[mask,'CO3'].median()
        means[j]=t.loc[mask,FACTORS].abs().mean()
        if boot is not None:
            w=weights[:,mask]; denom=w.sum(axis=1)
            sims[:,j]=np.einsum('bn,bnf->bf',w,boot[:,mask,:])/np.where(denom,denom,np.nan)[:,None]
    return x,means,n,nd,sims

def crossings(x,d):
    for j in range(1,len(x)-2):
        s=np.sign(d[j])
        if s*d[j-1]>0 and s*d[j+1]<0 and s*d[j+2]<0:
            yield j,int(s),x[j]-d[j]*(x[j+1]-x[j])/(d[j+1]-d[j])

def match(x,d,sign,low,high,loc):
    values=[v for _,s,v in crossings(x,d) if s==sign and low<=v<=high]
    return min(values,key=lambda v:abs(v-loc)) if values else np.nan

def save(rows,name):
    pd.DataFrame(rows).to_csv(DEST/name,index=False,encoding='utf-8-sig',float_format='%.8g')

def run():
    label=pd.read_csv(STATES,parse_dates=['Date'])
    discovery=joined(OOF.with_name('逐站逐日_OOF分组SHAP_gases_o3.csv'),label)
    discovery=discovery[discovery.Date<TEST_START].reset_index(drop=True)
    test=joined(OUT/'测试集_SHAP_gases_o3.csv',label)
    z=np.load(DEST/'gas_refits.npz'); weights=z['weights']; boot=np.abs(z['sh'])
    assert list(z['features'])==FACTORS and len(boot)==100 and len(test)==7304 and len(discovery)==17670
    original=pd.read_csv(OUT/'测试集_SHAP_gases_o3.csv',parse_dates=['Date'])
    assert original[KEY].equals(test[KEY])
    rows=[];candidates=[];contrasts=[];contrast_reps=[]
    for k in range(1,5):
        train=label[(label.Date<TEST_START)&(label.state==k)]
        grids={}
        for count in [8,12,10]:
            edges=np.unique(np.quantile(train.CO3,np.arange(1,count)/count))
            grids[count]=make_grid(test,k,edges,boot if count==10 else None,weights)
        disc=make_grid(discovery,k,edges)
        x,y,n,days,sims=grids[10]
        fixed=np.broadcast_to(np.abs(test[FACTORS].to_numpy()),(100,len(test),len(FACTORS)))
        fixed_sims=make_grid(test,k,edges,fixed,weights)[4]
        for part,(xx,vv,nn,dd,ss) in [('test',grids[10]),('discovery',disc)]:
            for j in range(len(xx)):
                for f,fac in enumerate(FACTORS):
                    rows.append(dict(state=k,period=part,bin=j+1,x=xx[j],n=nn[j],days=dd[j],factor=fac,mean_abs=vv[j,f],
                                     rank15=int((vv[j]>vv[j,f]).sum()+1) if np.isfinite(vv[j,f]) else np.nan,
                                     winner=FACTORS[np.argmax(vv[j])] if np.isfinite(vv[j,f]) else ''))
        xd,yd,*_=disc
        for a,b in combinations(range(len(FACTORS)),2):
            if b<len(FACTORS)-3:continue
            d=yd[:,a]-yd[:,b]
            for j,sign,anchor in crossings(xd,d):
                lo=xd[j-1];hi=xd[j+2]
                val=match(x,y[:,a]-y[:,b],sign,lo,hi,anchor)
                # To test relative ordering, average the two fixed bin means on each side of the discovery crossing.
                p=y[:,a]-y[:,b]; pboot=sims[:,:,a]-sims[:,:,b]
                flanks=np.array([np.mean(p[j-1:j+1]),np.mean(p[j+1:j+3])])*[sign,-sign]
                flankdraws=np.column_stack([pboot[:,j-1:j+1].mean(1),pboot[:,j+1:j+3].mean(1)])*[sign,-sign]
                contrasts.extend(flanks);contrast_reps.extend(flankdraws.T)
                hits=np.array([match(x,z,sign,lo,hi,anchor) for z in pboot])
                hits=hits[np.isfinite(hits)]
                fixed_hits=np.array([match(x,z,sign,lo,hi,anchor) for z in fixed_sims[:,:,a]-fixed_sims[:,:,b]])
                fixed_hits=fixed_hits[np.isfinite(fixed_hits)]
                matching_bins=[]
                for grid in [grids[8],grids[12]]:
                    matching_bins.append(np.isfinite(match(grid[0],grid[1][:,a]-grid[1][:,b],sign,lo,hi,anchor)))
                first,last=(FACTORS[a],FACTORS[b]) if sign>0 else (FACTORS[b],FACTORS[a])
                leaders='';global_swap=False
                if np.isfinite(val):
                    jj=min(q for q,s,v in crossings(x,p) if s==sign and v==val)
                    leadnames=[FACTORS[np.argmax(v)] for v in y[jj-1:jj+3]]
                    leaders='/'.join(leadnames)
                    global_swap=(leadnames==[first,first,last,last])
                low,high=np.quantile(hits,[.025,.975]) if len(hits) else [np.nan,np.nan]
                candidates.append(dict(state=k,before=first,after=last,j=j+1,anchor=anchor,match_low=lo,match_high=hi,
                                       test_point=val,test_hits=len(hits),cond_low=low,cond_high=high,fixed_hits=len(fixed_hits),
                                       eight=matching_bins[0],twelve=matching_bins[1],both_sides_lead15=global_swap,
                                       leaders15=leaders))
    theta=np.asarray(contrasts)
    ref=np.array(contrast_reps).T
    avail=np.all(np.isfinite(ref),axis=0)&np.isfinite(theta)&(np.nanstd(ref,axis=0)>0)
    sd=np.std(ref[:,avail],axis=0,ddof=1)
    # Approximate simultaneous two-sided bounds based on the maximum standardized refit deviation.
    crit=np.quantile(np.abs((ref[:,avail]-theta[avail])/sd).max(axis=1),.95,method='higher')
    lower=np.full(theta.shape,np.nan);lower[avail]=theta[avail]-crit*sd
    for i,c in enumerate(candidates):
        c['simul_lower_left'],c['simul_lower_right']=lower[i*2:i*2+2]
        c['both_flanks']=bool(np.all(lower[i*2:i*2+2]>0))
        c['verified']=bool(c['both_flanks'] and c['test_hits']>=80 and np.isfinite(c['test_point']) and c['eight'] and c['twelve'])
    save(rows,'gas_curves.csv');save(candidates,'gas_candidates.csv')
    q=pd.DataFrame(candidates).sort_values(['verified','both_flanks','test_hits'],ascending=False)
    print('candidates',len(q),'simultaneous bounds',avail.sum(),'q',crit,'independent matched',q.test_point.notna().sum(),flush=True)
    print(q.head(14).to_string(index=False))

if __name__=='__main__':run()
