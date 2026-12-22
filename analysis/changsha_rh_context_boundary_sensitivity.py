"""Recheck the prior signed humidity finding under sensitivity of scenario boundaries."""
from itertools import product

import hashlib

from changsha_joint_weather_support import ARCHIVE, EXPERIMENT, KEYS, ROOT, json, np, pd, write_csv


OUT = EXPERIMENT/'followup/boundary'


def window_means(data, use, point, refits, weights, ranges):
    result={}
    for tag,(lo,hi) in zip(('left','right'),ranges):
        member=use & data.Day_RH.between(lo,hi).to_numpy()
        dates=data.loc[member,'Date'].nunique()
        total=weights[:,member].sum(axis=1)
        sampled=(refits[:,member]*weights[:,member]).sum(axis=1)/np.where(total>0,total,np.nan)
        lo95,hi95=np.nanquantile(sampled,[.025,.975]) if np.isfinite(sampled).sum()>=90 else (np.nan,np.nan)
        result.update({f'{tag}_n':int(member.sum()),f'{tag}_dates':dates,
                       f'{tag}_mean':point[member].mean() if member.any() else np.nan,
                       f'{tag}_lo':lo95,f'{tag}_hi':hi95,f'{tag}_enough':bool(dates>=10 and member.sum()>=30)})
    result['same_direction']=bool(result['left_mean']>0 and result['right_mean']<0)
    result['intervals_exclude_zero']=bool(result['left_enough'] and result['right_enough']
                                          and result['left_lo']>0 and result['right_hi']<0)
    return result


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    reference=pd.read_csv(EXPERIMENT/'stratified/各因子SHAP过零点_交叉核验.csv')
    location=reference.loc[reference.state.eq(2)&reference.feature.eq('Day_RH'),'z'].item()
    original=pd.read_csv(EXPERIMENT/'stratified/极差标准化参数.csv').set_index('feature').loc['Day_RH']
    values=[max(0.,location-.17),location-.05,location+.05,min(1.,location+.17)]
    converted=original.train_min+np.array(values)*(original.train_max-original.train_min)
    ranges=[converted[:2],converted[2:]]
    full=pd.read_csv(EXPERIMENT/'四情景_逐站点日分组.csv',parse_dates=['Date'],float_precision='round_trip')
    tr=full[full.period.eq('训练期')]
    te=full[full.period.eq('留出期')].reset_index(drop=True)
    source=pd.read_csv(ARCHIVE/'测试集_SHAP_weather_o3.csv',parse_dates=['Date'])
    pd.testing.assert_frame_equal(source[KEYS],te[KEYS],check_exact=True)
    archive=ROOT/'outputs/changsha_four_states_20261120/阈值重训中间结果.npz'
    receipt=json.loads((EXPERIMENT/'sensitivity/分箱与重抽样设置.json').read_text('utf-8'))
    assert hashlib.sha256(archive.read_bytes()).hexdigest()==receipt['archived_sha256']
    with np.load(archive,allow_pickle=False) as draws:
        phi=draws['sh'][:,:,0]
        weights=draws['weights']
    assert phi.shape==weights.shape==(100,len(te))
    keys=['Site','get_season']
    rows=[]
    fields=['VC10','CPM']
    boundaries=tr.groupby(keys)[fields].quantile([.40,.50,.60]).unstack()
    limits=boundaries.reindex(pd.MultiIndex.from_frame(te[keys]))
    for vc,pm in product([.40,.50,.60],[.40,.50,.60,None]):
        match=te.VC10.to_numpy()>=limits['VC10'][vc].to_numpy()
        if pm is not None:
            match &= te.CPM.to_numpy()<=limits['CPM'][pm].to_numpy()
        if (vc,pm)==(.50,.50):
            np.testing.assert_array_equal(match,te.state.eq(2))
        rows.append(dict(vc_quantile=vc,pm_quantile=pm,scope='保留全部PM水平' if pm is None else 'PM偏低组',
                         records=match.sum(),dates=te.loc[match,'Date'].nunique(),
                         **window_means(te,match,source['相对湿度'].to_numpy(),phi,weights,ranges)))
    result=pd.DataFrame(rows)
    write_csv(result,OUT/'湿度转折对分组界线的敏感性.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(humidity_windows=[b.tolist() for b in ranges],
        model='Same pooled XGBoost and 100 paired dated model refits',scope='Change retrospective classification only'),
        indent=2),encoding='utf-8')
    print(result.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
