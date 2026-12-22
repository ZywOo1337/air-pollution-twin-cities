"""Compare humidity and solar attribution in occupied joint weather cells."""
import hashlib

from fit_changsha_four_context_threshold import blocks
from model_changsha_pm25_ozone import ROOT, json, np, pd, write_csv


EXPERIMENT = ROOT/'outputs/changsha_four_states_threshold_20261130'
OUT = EXPERIMENT/'followup/joint'
ARCHIVE = ROOT/'outputs/changsha_pm25_ozone_model_20261106'
KEYS = ['source_excel_row', 'Site', 'Date']
MIN_ROWS, MIN_DATES, MIN_BLOCKS = 30, 10, 4
REPEATS = 2000
FACTORS = ['Day_RH','Day_SSR']
MODEL_NAMES = ['统一XGBoost','四组分别拟合XGBoost']


def inputs():
    layout = pd.read_csv(EXPERIMENT/'四情景_逐站点日分组.csv', parse_dates=['Date'],float_precision='round_trip')
    heldout = layout[layout.period.eq('留出期')].reset_index(drop=True)
    train = layout[layout.period.eq('训练期')]
    minima,maxima = train[FACTORS].min(),train[FACTORS].max()
    coords = (heldout[FACTORS]-minima)/(maxima-minima)
    separate = pd.read_csv(EXPERIMENT/'stratified/留出期逐站SHAP.csv',parse_dates=['Date'])
    all_one = pd.read_csv(ARCHIVE/'测试集_SHAP_weather_o3.csv',parse_dates=['Date'])
    for part in (separate,all_one):
        pd.testing.assert_frame_equal(part[KEYS],heldout[KEYS],check_exact=True)
    np.testing.assert_array_equal(separate.state,heldout.state)
    assert len(heldout)==7304 and len(train)==28342 and train.Site.nunique()==10
    original = ROOT/'outputs/changsha_four_states_20261120/阈值重训中间结果.npz'
    receipt=json.loads((EXPERIMENT/'sensitivity/分箱与重抽样设置.json').read_text('utf-8'))
    assert hashlib.sha256(original.read_bytes()).hexdigest()==receipt['archived_sha256']
    with np.load(original,allow_pickle=False) as a:
        initial=a['sh']
        original_weights=a['weights']
    with np.load(EXPERIMENT/'stratified/block_refits.npz',allow_pickle=False) as a:
        np.testing.assert_array_equal(a['source_excel_row'],heldout.source_excel_row)
        second=a['phi']
        second_weights=a['weights']
    models = [(all_one[['相对湿度','太阳辐射']].to_numpy(),initial,original_weights),
              (separate[['RH_shap','SSR_shap']].to_numpy(),second,second_weights)]
    for point,boot,weights in models:
        assert point.shape==(7304,2) and boot.shape==(100,7304,2) and weights.shape==(100,7304)
    metrics = [dict(key=name, original=d, fixed=np.abs(p[:,0])-np.abs(p[:,1]),
                    refits=np.abs(b[:,:,0])-np.abs(b[:,:,1]), weights=w)
               for (p,b,w),name,d in zip(models,MODEL_NAMES,['统一','分别拟合'])]
    return heldout,coords.to_numpy(),minima.to_numpy(),maxima.to_numpy(),metrics


def date_replicates(heldout):
    nested=blocks(heldout,14)
    groups=[rows for season in nested for rows in season]
    location=np.empty(len(heldout),dtype=int)
    for i,g in enumerate(groups):
        location[g]=i
    rng=np.random.default_rng(20261130)
    draws=np.zeros((REPEATS,len(groups)),dtype=int)
    offset=0
    for item in nested:
        size=len(item)
        picks=rng.integers(size,size=(REPEATS,size))
        for i in range(size):
            draws[:,offset+i]=(picks==i).sum(axis=1)
        offset+=size
    return location,draws


def grid(heldout,coords, min_value,max_value,labels,size,met,location,draws):
    inside=np.all((coords>=0)&(coords<=1),axis=1)
    centers=(np.arange(size)+.5)/size
    edges=np.linspace(0.,1.,size+1)
    hi=np.searchsorted(edges[1:-1],coords[:,0],side='right')
    si=np.searchsorted(edges[1:-1],coords[:,1],side='right')
    code=(labels-1)*size*size+hi*size+si
    total=4*size*size
    counts=np.bincount(code[inside],minlength=total)
    assert counts.sum()==inside.sum()
    table=[]
    boot=[]
    for g in range(total):
        state=1+g//(size*size)
        x,y=divmod(g%(size*size),size)
        chosen=(code==g)&inside
        n=int(counts[g])
        days=heldout.loc[chosen,'Date'].nunique()
        n_blocks=np.unique(location[chosen]).size
        ok=n>=MIN_ROWS and days>=MIN_DATES and n_blocks>=MIN_BLOCKS
        effect=refit_low=refit_high=lo=hi=np.nan
        sims=np.full(REPEATS,np.nan)
        if ok:
            observed=met['fixed'][chosen]
            effect=observed.mean()
            weights=met['weights'][:,chosen]
            den=weights.sum(axis=1)
            values=(met['refits'][:,chosen]*weights).sum(axis=1)/np.where(den>0,den,np.nan)
            if np.isfinite(values).sum()>=90:
                refit_low,refit_high=np.nanquantile(values,[.025,.975])
            block_count=np.bincount(location[chosen],minlength=draws.shape[1])
            block_value=np.bincount(location[chosen],weights=observed,minlength=draws.shape[1])
            drawn_count=draws@block_count
            sims=(draws@block_value)/np.where(drawn_count>0,drawn_count,np.nan)
            if np.isfinite(sims).sum()>=.98*len(sims):
                lo,hi=np.nanquantile(sims,[.025,.975])
        table.append(dict(state=state,rh_index=x+1,radiation_index=y+1,
                          RH_center=centers[x],SSR_center=centers[y],n=n,dates=days,blocks=n_blocks,
                          RH_lo_raw=min_value[0]+edges[x]*(max_value[0]-min_value[0]),
                          RH_hi_raw=min_value[0]+edges[x+1]*(max_value[0]-min_value[0]),
                          SSR_lo_raw=min_value[1]+edges[y]*(max_value[1]-min_value[1]),
                          SSR_hi_raw=min_value[1]+edges[y+1]*(max_value[1]-min_value[1]),
                          mean_diff=effect,lo95=lo,hi95=hi,refit_lo=refit_low,refit_hi=refit_high,
                          supported=int(ok)))
        boot.append(sims)
    out=pd.DataFrame(table)
    assess=out.lo95.notna()
    draws=np.asarray(boot)[assess]
    se=np.nanstd(draws,axis=1,ddof=1)
    # The maximum standardized error provides a simultaneous band across occupied cells.
    valid=se>0
    centered=draws[valid]-out.loc[assess,'mean_diff'].to_numpy()[valid,None]
    critical=np.nanquantile(np.nanmax(np.abs(centered/se[valid,None]),axis=0),.95)
    out['simultaneous_lo']=np.nan
    out['simultaneous_hi']=np.nan
    out.loc[assess,'simultaneous_lo']=out.loc[assess,'mean_diff']-critical*se
    out.loc[assess,'simultaneous_hi']=out.loc[assess,'mean_diff']+critical*se
    out['direction']=np.select([(out.simultaneous_lo>0)&(out.refit_lo>0),
                               (out.simultaneous_hi<0)&(out.refit_hi<0)],[1,-1],default=0)
    return out


def adjacent(table):
    found=[]
    for state, rows in table.groupby('state'):
        index=rows.set_index(['rh_index','radiation_index'])
        for key, cell in index.iterrows():
            for shift in [(1,0),(0,1)]:
                other=tuple(np.add(key,shift))
                if other in index.index and index.loc[other,'direction']*cell.direction==-1:
                    found.append(dict(state=state,RH_start=cell.RH_center,SSR_start=cell.SSR_center,
                                      RH_stop=index.loc[other,'RH_center'],SSR_stop=index.loc[other,'SSR_center']))
    return found


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    data,coord,mn,mx,mod=inputs()
    block,draw=date_replicates(data)
    summaries,maps,neighbors=[],[],[]
    for fit in mod:
        for definition,names in [('通风中位数','state'),('气象Kmeans','state_kmeans')]:
            for size in [8,10,12] if definition=='通风中位数' else [10]:
                labels=data[names].to_numpy()
                columns=grid(data,coord,mn,mx,labels,size,fit,block,draw)
                if definition=='通风中位数' and size==10:
                    target=OUT/('grid.csv' if fit['original']=='统一' else 'grid_stratified.csv')
                    write_csv(columns,target)
                key=dict(model=fit['key'],definition=definition,bins=size)
                maps.append(columns.assign(**key))
                for state,g in columns.groupby('state'):
                    ok=g.supported.eq(1)
                    summaries.append(dict(**key,state=state,in_range=g.n.sum(),supported_records=g.loc[ok,'n'].sum(),
                                          occupied_cells=g.n.gt(0).sum(),supported_cells=ok.sum(),
                                          RH_cells=g.direction.eq(1).sum(),solar_cells=g.direction.eq(-1).sum(),
                                          raw_solar_higher_cells=(g.mean_diff<0).sum()))
                for switch in adjacent(columns):
                    neighbors.append(dict(**key,**switch))
    write_csv(pd.concat(maps,ignore_index=True),OUT/'各尺度联合分箱核验.csv')
    summary=pd.DataFrame(summaries)
    write_csv(summary,OUT/'四情景联合证据汇总.csv')
    write_csv(pd.DataFrame(neighbors,columns=['model','definition','bins','state','RH_start','SSR_start','RH_stop','SSR_stop']),
              OUT/'局部相邻区间方向反转.csv')
    tests=[]
    for lo,hi in [(.40,.45),(.40,.475),(.40,.50),(.375,.50)]:
        select=(coord[:,0]>=lo)&(coord[:,0]<hi)&(coord[:,1]>=lo)&(coord[:,1]<hi)&data.state.eq(2).to_numpy()
        tests.append(dict(state=2,z_min=lo,z_max=hi,records=int(select.sum()), dates=data.loc[select,'Date'].nunique()))
    write_csv(pd.DataFrame(tests),OUT/'候选交点附近同站点日支持.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(axes='Each variable minmax scaled on 28,342 earlier station-days',
             definition='Point difference ABS(RH SHAP) minus ABS(radiation SHAP) on the same station-date',
             support=[MIN_ROWS,MIN_DATES,MIN_BLOCKS], block_days=14, date_draws=REPEATS, fixed_parameter_refits=100,
             credible_cell='Matching sign after simultaneous date bootstrap band and training/validation refit percentile interval'),
             ensure_ascii=False,indent=2),encoding='utf-8')
    print(summary.to_string(index=False),flush=True)
    print('adjacent switches',len(neighbors),'matched candidates',tests,flush=True)


if __name__=='__main__':
    main()
