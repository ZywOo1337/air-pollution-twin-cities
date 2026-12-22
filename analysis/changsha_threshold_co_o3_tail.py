"""Post hoc tail crossing of CO and O3. Report any sustained dominance through the last supported bin."""
from changsha_threshold_gas_pairs import *


def tail(x,mu,min_after,require_first):
    first,second=FACTORS.index('CO'),FACTORS.index('O₃')
    valid=np.isfinite(mu[:,first])&np.isfinite(x)
    if not valid.any() or not valid[-1]:return np.nan
    d=mu[:,first]-mu[:,second]
    w=np.argmax(np.nan_to_num(mu,nan=-np.inf),axis=1)
    for j in range(1,len(x)-min_after):
        if not valid[j-1:].all() or not (np.all(d[j-1:j+1]>0) and np.all(d[j+1:]<0)):continue
        if require_first and not (np.all(w[j-1:j+1]==first) and np.all(w[j+1:]==second)):continue
        return x[j]-d[j]*(x[j+1]-x[j])/(d[j+1]-d[j])
    return np.nan


def run_tail():
    label=pd.read_csv(STATES,parse_dates=['Date'])
    disc=joined(OOF.with_name('逐站逐日_OOF分组SHAP_gases_o3.csv'),label)
    disc=disc[disc.Date<TEST_START].reset_index(drop=True)
    test=joined(OUT/'测试集_SHAP_gases_o3.csv',label)
    z=np.load(DEST/'gas_refits.npz');weights=z['weights'];boot=np.abs(z['sh'])
    smaller=[('验证第1年',test[test.Date<'2024-03-01']),('验证第2年',test[test.Date>='2024-03-01'])]
    rows=[]
    for k in range(1,5):
        tr=label[(label.Date<TEST_START)&(label.state==k)]
        for ct in [10,8,12]:
            edges=np.unique(np.quantile(tr.CO3,np.arange(1,ct)/ct))
            for period,df in [('筛选期',disc),('验证期',test)]+(smaller if ct==10 else []):
                refit=(period=='验证期' and ct==10)
                x,y,n,days,sims=make_grid(df,k,edges,boot if refit else None,weights)
                row=dict(state=k,period=period,bins=ct,x_last=x[-1],n_last=n[-1],days_last=days[-1],x_prior=x[-2],n_prior=n[-2],days_prior=days[-2])
                for name,after,leader in [('pair_one',1,False),('pair_two',2,False),('first_one',1,True),('first_two',2,True)]:
                    row[name]=tail(x,y,after,leader)
                    if refit:
                        vals=np.array([tail(x,sim,after,leader) for sim in sims])
                        vals=vals[np.isfinite(vals)]
                        row[name+'_hits']=len(vals)
                        lo,hi=np.quantile(vals,[.025,.975]) if len(vals) else (np.nan,np.nan)
                        row[name+'_lo']=lo;row[name+'_hi']=hi
                rows.append(row)
    save(rows,'CO_O3_tail.csv')
    q=pd.DataFrame(rows)
    print(q[q.bins==10][['state','period','pair_one','first_two','first_two_hits','first_two_lo','first_two_hi']].to_string(index=False))
    print(q[q.period=='验证期'][['state','bins','pair_two','first_two']].to_string(index=False))

if __name__=='__main__':run_tail()
