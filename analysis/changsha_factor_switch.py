"""Select weather drivers in earlier rolling predictions and check switches in the later holdout."""
from changsha_factor_switch_boot import DEST, MET, ROOT, OUT, TEST_START, np, pd

KEY = ['source_excel_row','Site','Date','CO3']
ALL = MET + ['O₃', '年内季节周期','长期时间趋势','站点']
STATES = ROOT/'outputs/changsha_four_states_20261120/全部站点日四情景.csv'
OOF = ROOT/'outputs/changsha_episode_analysis_20261108/模型验证/OOF解释/逐站逐日_OOF分组SHAP_weather_o3.csv'


def joined(path, labels):
    t = pd.read_csv(path, parse_dates=['Date'])
    v = t.merge(labels[KEY+['state']], on=KEY, validate='1:1')
    assert len(v)==len(t)
    return v.sort_values(['Date','Site']).reset_index(drop=True)


def summarize(t, k, edges):
    rows = []
    bins = np.searchsorted(edges,t.CO3)
    for b in range(len(edges)+1):
        idx = np.flatnonzero(t.state.eq(k) & (bins==b))
        g = t.iloc[idx]
        valid = len(g)>=30 and g.Date.nunique()>=10
        means = g[MET].abs().mean() if valid else pd.Series(np.nan,index=MET)
        rows.append(dict(state=k,bin=b+1,x=g.CO3.median(),n=len(g),dates=g.Date.nunique(),
                         ok=int(valid),first=means.idxmax() if valid else '',**means.to_dict()))
    return pd.DataFrame(rows), bins


def roots(x, d):
    return [(j, np.sign(d[j+1]-d[j]), x[j]-d[j]*(x[j+1]-x[j])/(d[j+1]-d[j]))
            for j in range(len(x)-1) if d[j]*d[j+1]<0]


def pair_crosses(frame,a,b):
    return roots(frame.x.to_numpy(),(frame[a]-frame[b]).to_numpy())


def main():
    DEST.mkdir(exist_ok=True)
    labels=pd.read_csv(STATES,parse_dates=['Date'])
    discovery=joined(OOF,labels).loc[lambda t:t.Date<TEST_START].reset_index(drop=True)
    test=joined(OUT/'测试集_SHAP_weather_o3.csv',labels)
    gases=joined(OUT/'测试集_SHAP_gases_o3.csv',labels)
    assert test[KEY].equals(gases[KEY]) and len(test)==7304 and discovery.Date.max()<test.Date.min()
    print('discovery',len(discovery),discovery.Date.min(),discovery.Date.max(),flush=True)
    rankrows=[]; plotrows=[]; pairs=[]; candidates=[]; leader_changes=[]
    refit=DEST/'weather_block_refits.npz'
    boot=None
    if refit.exists():
        with np.load(refit) as z:
            if len(z['weights'])==100:
                assert list(z['features'])==MET
                boot=np.abs(z['sh']);weights=z['weights']
        if boot is not None:
            old=np.load(STATES.parent/'阈值重训中间结果.npz')
            np.testing.assert_array_equal(old['weights'],weights)
            np.testing.assert_allclose(boot[:,:,[MET.index('相对湿度'),MET.index('太阳辐射')]],np.abs(old['sh']),atol=.003)
    for k in range(1,5):
        for period, df in [('筛选期',discovery),('验证期',test)]:
            sub=df[df.state==k]
            ranking=sub[ALL].abs().mean().sort_values(ascending=False)
            weather_order=ranking[ranking.index.isin(MET)].index.tolist()
            if period=='筛选期':
                a,b=weather_order[:2]
            for r,(name,value) in enumerate(ranking.items(),1):
                rankrows.append(dict(state=k,period=period,n=len(sub),feature=name,mean_abs=value,rank_all=r,
                                     rank_weather=weather_order.index(name)+1 if name in MET else np.nan))
        pairs.append(dict(state=k,a=a,b=b,test_first=weather_order[0],test_second=weather_order[1]))
        print('state',k,a,b,'test:',weather_order[:3],flush=True)
        series={}; grids={}
        for count in [8,12,10]:
            edges=np.unique(np.quantile(labels.loc[(labels.Date<TEST_START)&(labels.state==k),'CO3'],np.arange(1,count)/count))
            frame,binidx=summarize(test,k,edges)
            series[count]=pair_crosses(frame,a,b)
            grids[count]=frame
        older,_=summarize(discovery,k,edges)
        alt,_=summarize(gases,k,edges)
        frame['a']=a;frame['b']=b;frame['value_a']=frame[a];frame['value_b']=frame[b]
        frame['diff_lo']=np.nan;frame['diff_hi']=np.nan
        x=frame.x.to_numpy()
        bd=np.full((100,len(x)),np.nan)
        if boot is not None:
            delta=boot[:,:,MET.index(a)]-boot[:,:,MET.index(b)]
            for j in np.flatnonzero(frame.ok):
                mask=(test.state==k).to_numpy() & (binidx==j)
                w=weights[:,mask]
                den=w.sum(axis=1)
                bd[:,j]=(w*delta[:,mask]).sum(axis=1)/np.where(den,den,np.nan)
                frame.loc[j,['diff_lo','diff_hi']]=np.nanquantile(bd[:,j],[.025,.975])
        plotrows.extend(frame.to_dict('records'))
        # Exploratory scan: two members outside the selected pair can also exchange the top rank.
        def transitions(table):
            names=table['first'].tolist()
            for q,(left,right) in enumerate(zip(names,names[1:])):
                if not left or not right or left==right:
                    continue
                d=(table[left]-table[right]).to_numpy()
                u=table.x.to_numpy()
                at=u[q]-d[q]*(u[q+1]-u[q])/(d[q+1]-d[q])
                yield q,left,right,at
        for j,left,right,at in transitions(frame):
            low=x[max(0,j-1)];high=x[min(len(x)-1,j+2)]
            def replicated(t):
                return any(l==left and r==right and low<=v<=high for _,l,r,v in transitions(t))
            leaders=frame['first'].tolist()
            sustained=j>=1 and leaders[j-1:j+3]==[left,left,right,right]
            hits=0
            if boot is not None:
                # Check the leader against all 11 factors, keeping the same neighbouring O3 window.
                smoothed=np.full((100,len(x),len(MET)),np.nan)
                for q in range(max(0,j-2),min(len(x),j+4)):
                    if not frame.ok.iloc[q]: continue
                    mask=(test.state==k).to_numpy() & (binidx==q)
                    w=weights[:,mask]
                    den=w.sum(axis=1)
                    smoothed[:,q,:]=np.einsum('bn,bnf->bf',w,boot[:,mask,:])/np.where(den,den,np.nan)[:,None]
                winner=np.argmax(np.nan_to_num(smoothed,nan=-np.inf),axis=2)
                found=np.zeros(100,dtype=bool)
                for q in range(max(0,j-2),min(len(x)-1,j+3)):
                    diff=smoothed[:,:,MET.index(left)]-smoothed[:,:,MET.index(right)]
                    with np.errstate(invalid='ignore',divide='ignore'):
                        point=x[q]-diff[:,q]*(x[q+1]-x[q])/(diff[:,q+1]-diff[:,q])
                    found|=(winner[:,q]==MET.index(left)) & (winner[:,q+1]==MET.index(right)) & (point>=low) & (point<=high)
                hits=int(found.sum())
            bins_ok=all(replicated(grids[count]) for count in [8,12])
            older_ok=replicated(older);gas_ok=replicated(alt)
            leader_changes.append(dict(state=k,before=left,after=right,x=at,sustained=sustained,hits=hits,
                                       bins_ok=bins_ok,discovery_ok=older_ok,gases_ok=gas_ok,
                                       passes=sustained and hits>=80 and bins_ok and older_ok and gas_ok))
        for i,(j,sign,x0) in enumerate(series[10]):
            xl=x[max(0,j-1)];xr=x[min(len(x)-1,j+2)]
            if i: xl=max(xl,(series[10][i-1][2]+x0)/2)
            if i+1<len(series[10]): xr=min(xr,(series[10][i+1][2]+x0)/2)
            def matches(rr):
                return [v for _,s,v in rr if s==sign and xl<=v<=xr]
            hits=[]
            if boot is not None:
                for values in bd:
                    opts=matches(roots(x,values))
                    if opts:hits.append(min(opts,key=lambda v:abs(v-x0)))
            before,after=(b,a) if sign>0 else (a,b)
            leaders=frame['first'].tolist()
            local=leaders[j:j+2]==[before,after]
            sustained=j>=1 and leaders[j-1:j+3]==[before,before,after,after]
            repeat_bins=all(matches(series[num]) for num in (8,12))
            repeat_oof=bool(matches(pair_crosses(older,a,b)))
            repeat_gases=bool(matches(pair_crosses(alt,a,b)))
            stable=sustained and len(hits)>=80 and repeat_bins and repeat_oof and repeat_gases
            candidates.append(dict(state=k,before=before,after=after,x=x0,left_x=x[j],right_x=x[j+1],
                leads=local,sustained=sustained,hits=len(hits) if boot is not None else np.nan,
                conditional_lo=np.quantile(hits,.025) if hits else np.nan,conditional_hi=np.quantile(hits,.975) if hits else np.nan,
                bins_ok=repeat_bins,discovery_ok=repeat_oof,gases_ok=repeat_gases,passes=stable))
    for name,rows in [('rank',rankrows),('curves',plotrows),('pairs',pairs),('crossings',candidates),('leaders',leader_changes)]:
        pd.DataFrame(rows).to_csv(DEST/(name+'.csv'),index=False,encoding='utf-8-sig')
    folder=ROOT/'00_论文工作台/03_实验结果/01_长沙/04_扩散与PM四情景/先筛因子再检验交点'
    folder.mkdir(parents=True,exist_ok=True)
    titles={'state':'情景','period':'时段','n':'站点日数','feature':'因子','mean_abs':'平均绝对SHAP',
            'rank_all':'模型全部因子排名','rank_weather':'气象因子排名','before':'低浓度侧因子','after':'高浓度侧因子',
            'x':'O3浓度（原表尺度）','sustained':'交点两侧各连续两档首位','hits':'100次重训同方向复现次数',
            'bins_ok':'8和12档均复现','discovery_ok':'筛选时期附近复现','gases_ok':'加入其他气体后复现',
            'passes':'通过综合核验','first':'该档首位气象因子','bin':'O3档号','ok':'样本支持达标',
            'dates':'不同日期数','a':'筛选因子甲','b':'筛选因子乙','value_a':'甲平均绝对SHAP','value_b':'乙平均绝对SHAP',
            'diff_lo':'甲减乙差值95%区间下限','diff_hi':'甲减乙差值95%区间上限',
            'left_x':'左档浓度中位数','right_x':'右档浓度中位数','leads':'相邻两档首位确实互换',
            'conditional_lo':'复现交点的条件区间下限','conditional_hi':'复现交点的条件区间上限'}
    state_names=labels.drop_duplicates('state').set_index('state').state_name
    for rows,name in [(rankrows,'全部因子排序'),(plotrows,'逐档曲线与实际首位'),(candidates,'预选因子交点核验'),
                      (leader_changes,'全部气象因子首位互换核验')]:
        table=pd.DataFrame(rows)
        table['state']=table.state.map(state_names)
        table.rename(columns=titles).to_csv(folder/(name+'.csv'),index=False,encoding='utf-8-sig')
    print(pd.DataFrame(candidates).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
