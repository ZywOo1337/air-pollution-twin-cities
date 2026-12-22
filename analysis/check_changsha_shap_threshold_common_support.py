"""Re-evaluate fixed humidity contrasts on matched Changsha weather support."""
import hashlib

from audit_changsha_rh_observed_20261202 import endpoint_components
from model_changsha_pm25_ozone import OUT as POOLED, ROOT, SOURCE, json, load_records, np, pd, write_csv
from scipy.optimize import linear_sum_assignment


BASE = ROOT/'outputs/changsha_four_states_threshold_20261130'
OUT = ROOT/'outputs/changsha_manuscript_review/day_ahead/threshold_independent'
KEYS = ['source_excel_row','Site','Date']
STRATA = ['Site','get_season','custom_year']
CORE = ['log_ssr','Day_T2m','CO3','log_vc']
RAIN = CORE+['log_rain']
MATCHERS = {'matched_core':CORE,'matched_core_and_rain':RAIN}
CONTRASTS = ['signed_rh_1','rh_vs_solar_1','signed_rh_2','rh_vs_solar_2']


def prepare():
    raw = load_records(SOURCE)
    raw['log_ssr'] = np.log1p(raw.Day_SSR.clip(lower=0))
    raw['log_vc'] = np.log1p((raw.Wind_speed*raw.Day_BLH).clip(lower=0))
    raw['log_rain'] = np.log1p(raw.Day_TP.clip(lower=0))
    reference = raw[raw.Date.lt(pd.Timestamp('2019-03-01'))][RAIN]
    scale = reference.quantile(.75)-reference.quantile(.25)
    assert scale.gt(0).all()
    early = pd.read_csv(BASE/'paired_rh_solar/滚动验证逐站点日SHAP.csv',parse_dates=['Date'])
    holdout = pd.read_csv(BASE/'stratified/留出期逐站SHAP.csv',parse_dates=['Date'])
    pooled = pd.read_csv(POOLED/'测试集_SHAP_weather_o3.csv',parse_dates=['Date'])
    pd.testing.assert_frame_equal(pooled[KEYS],holdout[KEYS])
    holdout = holdout[KEYS+['state']].assign(model1_rh=pooled['相对湿度'],model1_solar=pooled['太阳辐射'],
                                           model2_rh=holdout.RH_shap,model2_solar=holdout.SSR_shap)
    frames = {'early_2019_2022':early,'holdout_2023_2024':holdout}
    keep = KEYS+['state','model1_rh','model1_solar','model2_rh','model2_solar']
    meta = raw[KEYS+STRATA[1:]+['Day_RH',*RAIN]]
    for name, frame in frames.items():
        data = frame[keep].merge(meta,on=KEYS,validate='one_to_one')
        assert len(data)==len(frame) and data[RAIN].notna().all().all()
        assert len(data) in (14289,7304)
        for i in (1,2):
            rh, solar = data[f'model{i}_rh'], data[f'model{i}_solar']
            data[f'signed_rh_{i}']=rh
            data[f'rh_vs_solar_{i}']=rh.abs()-solar.abs()
        frames[name] = data[data.Day_RH.between(0,100)].copy()
    return frames,scale


def subgroup(frame,left,right,include_right_end):
    lo = frame.Day_RH.between(*left,inclusive='left')
    hi = frame.Day_RH.between(*right,inclusive='both' if include_right_end else 'left')
    assert not (lo&hi).any()
    return frame[lo|hi].assign(window_hi=hi[lo|hi])


def adjacency(left,right,covariates,scale):
    delta = right[covariates].to_numpy()[:,None,:]-left[covariates].to_numpy()[None,:,:]
    standard = delta/scale[covariates].to_numpy()
    rms = np.sqrt(np.mean(standard**2,axis=2))
    days = np.abs((right.Date.to_numpy()[:,None]-left.Date.to_numpy()[None,:])
                  / np.timedelta64(1,'D'))
    valid = (np.abs(standard).max(axis=2)<=.85)&(rms<=.65)&(days<=45)
    return standard,rms,days,valid


def balance_weather(frame, covariates, scale):
    selected = []
    for _, group in frame.groupby(STRATA):
        left = group[~group.window_hi].sort_values('Date')
        right = group[group.window_hi].sort_values('Date')
        if left.empty or right.empty:
            continue
        _,rms,days,valid = adjacency(left,right,covariates,scale)
        unmatched = len(left)+len(right)+1
        cost = np.where(valid,rms+.05*days/45,unmatched**2)
        r,c = linear_sum_assignment(np.column_stack([cost,np.full((len(right),len(right)),unmatched)]))
        r,c = r[c<len(left)],c[c<len(left)]
        assert valid[r,c].all()
        if len(r):
            row = right.iloc[r].reset_index(drop=True)[STRATA].copy()
            fields = ['source_excel_row','Date','Day_RH',*RAIN,*CONTRASTS]
            row = pd.concat([row, right.iloc[r][fields].reset_index(drop=True).add_prefix('high_'),
                             left.iloc[c][fields].reset_index(drop=True).add_prefix('mid_')],axis=1)
            row = row.rename(columns={'high_Date':'high_date','mid_Date':'mid_date'})
            row['calendar_gap']=days[r,c]
            row['distance_iqr']=rms[r,c]
            selected.append(row)
    return pd.concat(selected,ignore_index=True) if selected else pd.DataFrame()


def record(results, balances, subset, matches, weight, metadata, scale):
    if matches is None:
        n_left = int((~subset.window_hi).sum())
        n_right = int(subset.window_hi.sum())
        left = subset[~subset.window_hi]
        right = subset[subset.window_hi]
        if not n_left or not n_right:
            return
        mean_left = np.average(left[CONTRASTS+RAIN],weights=weight[~subset.window_hi],axis=0)
        mean_right = np.average(right[CONTRASTS+RAIN],weights=weight[subset.window_hi],axis=0)
        low_days, high_days = left.Date.nunique(), right.Date.nunique()
        independent,c_eff = np.nan,np.nan
        dates = (left.Date,right.Date)
        effects = [np.nan]*len(CONTRASTS)
    else:
        if matches.empty:
            return
        n_left = n_right = len(matches)
        mean_left = matches[['mid_'+f for f in CONTRASTS+RAIN]].mean().to_numpy()
        mean_right = matches[['high_'+f for f in CONTRASTS+RAIN]].mean().to_numpy()
        connected = endpoint_components(matches,14).value_counts()
        independent = len(connected)
        c_eff = float(connected.sum()**2/(connected**2).sum())
        dates = (matches.mid_date,matches.high_date)
        low_days, high_days = (s.nunique() for s in dates)
        effects = [(matches['high_'+f]-matches['mid_'+f]).groupby(matches.high_date).mean().mean()
                   for f in CONTRASTS]
    for k, target in enumerate(CONTRASTS):
        results.append(dict(**metadata,target=target,low_n=n_left,high_n=n_right,low_days=low_days,
                            high_days=high_days,unique_days=pd.concat(dates,ignore_index=True).nunique(),
                            pair_dependence_components=independent,effective_components=c_eff,
                            left=mean_left[k],right=mean_right[k],high_minus_low=mean_right[k]-mean_left[k],
                            equal_high_date_weight_contrast=effects[k]))
    for index, feature in enumerate(RAIN,start=len(CONTRASTS)):
        balances.append(dict(**metadata,feature=feature,training_iqr=scale[feature],
                             high_minus_low_in_iqr=(mean_right[index]-mean_left[index])/scale[feature]))


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    frames,scale=prepare()
    upstream=pd.read_csv(BASE/'followup/season_site/湿度过零点_固定窗口定义.csv').iloc[0]
    windows = {
        'signed_windows':((upstream.left_rh_low,upstream.left_rh_high),(upstream.right_rh_low,100)),
        'approach_dip':((70,80),(80,90)),
        'leave_dip':((80,90),(90,100)),
    }
    results,balances,matches_out=[],[],[]
    for period, data in frames.items():
        for label, limits in windows.items():
            for scenario in ([2, 'better_all_PMs'] if label=='signed_windows' else [1,2,3,4]):
                states = data.state.isin([1,2]) if scenario=='better_all_PMs' else data.state.eq(scenario)
                selected = subgroup(data[states],*limits,include_right_end=limits[1][1]==100)
                meta=dict(period=period,comparison=label,scenario=scenario)
                record(results,balances,selected,None,np.ones(len(selected)),dict(**meta,method='nominal'),scale)
                common = selected.groupby(STRATA).window_hi.transform('nunique').eq(2)
                both = selected[common].copy()
                if len(both):
                    sizes = both.groupby(STRATA+['window_hi']).Date.transform('size')
                    weight = sizes.groupby([both[field] for field in STRATA]).transform('min')/sizes
                    record(results,balances,both,None,weight,dict(**meta,method='exact_composition'),scale)
                for method, fields in MATCHERS.items():
                    pairs = balance_weather(selected,fields,scale)
                    extra=dict(**meta,method=method)
                    record(results,balances,selected,pairs,None,extra,scale)
                    if len(pairs):
                        matches_out.append(pairs.assign(**extra))
    summary = pd.DataFrame(results)
    write_csv(summary,OUT/'固定湿度区间_SHAP共同支持对照.csv')
    write_csv(pd.DataFrame(balances),OUT/'共同支持气象差异_训练期IQR单位.csv')
    write_csv(pd.concat(matches_out,ignore_index=True),OUT/'跨湿度区间_无放回配对清单.csv')
    (OUT/'protocol.json').write_text(json.dumps(dict(
        source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        period='Fixed archived 2019–2022 OOF and 2023–2024 holdout explained predictions',
        contrast='signed RH and paired absolute RH minus radiation attribution within the same station-day',
        windows=windows, daily_rh_0_100=True, exact_strata=STRATA,
        reference_scale_cutoff='2019-03-01', matching_fields=MATCHERS,
        match_rule='maximize number of unique station-day pairs; tie-break on weather RMS+0.05 date gap/45',
        calipers={'each_IQR':.85,'rms_IQR':.65,'date_gap_days':45},
        support='14-day endpoint connectivity and Kish effective components; descriptive point estimates, no new inferential bands or searched switch',
    ),ensure_ascii=False,indent=2),encoding='utf-8')
    review=summary[summary.scenario.eq(2)&summary.target.isin(['signed_rh_2','rh_vs_solar_2'])]
    print(review.round(4).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
