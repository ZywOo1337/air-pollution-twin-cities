"""Certify the attainable weather mean balance across allowable humidity pairs."""
from check_changsha_shap_threshold_common_support import BASE, OUT, RAIN, STRATA, adjacency, prepare, subgroup
from model_changsha_pm25_ozone import np, pd, write_csv
from scipy.optimize import linprog


def edges(selected,scale):
    matches=[]
    for _,group in selected.groupby(STRATA):
        left = group[~group.window_hi]
        right = group[group.window_hi]
        if left.empty or right.empty:
            continue
        delta,_,_,valid=adjacency(left,right,RAIN,scale)
        i,j=np.where(valid)
        edge_frame = pd.DataFrame(delta[i,j],columns=RAIN).assign(
            high_date=right.Date.iloc[i].to_numpy(),mid_date=left.Date.iloc[j].to_numpy(),
            high_row=right.source_excel_row.iloc[i].to_numpy(),
            mid_row=left.source_excel_row.iloc[j].to_numpy())
        for feature in ['signed_rh_2','rh_vs_solar_2']:
            edge_frame['high_'+feature] = right[feature].iloc[i].to_numpy()
            edge_frame['mid_'+feature] = left[feature].iloc[j].to_numpy()
        matches.append(edge_frame)
    return pd.concat(matches,ignore_index=True)


def group_membership(frame,last_column,endpoint):
    basis = [pd.get_dummies(frame[f'{side}_{endpoint}']).to_numpy(float).T for side in ['high','mid']]
    matrix = np.vstack(basis)
    return np.column_stack([matrix,np.full(len(matrix),last_column)])


def certificate(frame,cap,endpoint):
    delta = frame[RAIN].to_numpy()
    count = len(delta)
    weights_sum = np.r_[np.ones(count),0][None,:]
    objective = np.r_[np.zeros(count),1]
    inequalities = np.column_stack([np.vstack([delta.T,-delta.T]),-np.ones(2*len(RAIN))])
    bounds = np.zeros(len(inequalities))
    if cap is not None:
        incidence = group_membership(frame,0,endpoint)
        inequalities = np.vstack([inequalities,incidence])
        bounds=np.r_[bounds,np.full(len(incidence),cap)]
    linear = linprog(objective,A_ub=inequalities,b_ub=bounds,A_eq=weights_sum,b_eq=[1],
                     bounds=(0,None),method='highs')
    if not linear.success:
        assert linear.status==2
        return np.nan,np.nan
    assert np.isclose(linear.x[:-1].sum(),1)
    assert np.isclose(abs(linear.x[:-1]@delta).max(),linear.fun,atol=1e-7)
    return float(linear.fun),float(1/(linear.x[:-1]**2).sum())


def exact_balance_minimum_weight(frame,endpoint):
    delta = frame[RAIN].to_numpy()
    count = len(delta)
    eq = np.column_stack([np.vstack([np.ones(count),delta.T]),np.zeros(len(RAIN)+1)])
    incidence = group_membership(frame,-1,endpoint)
    opt = linprog(np.r_[np.zeros(count),1],A_ub=incidence,b_ub=np.zeros(len(incidence)),
                  A_eq=eq,b_eq=np.r_[1,np.zeros(len(RAIN))],bounds=(0,None),method='highs')
    if not opt.success:
        assert opt.status==2
        return np.nan
    assert abs(opt.x[:-1]@delta).max()<1e-7
    return float(opt.fun)


def attribution_ranges(frame, tolerance):
    """Extrema over all shared weights with prespecified balance and concentration limits."""
    delta = frame[RAIN].to_numpy().T
    row_groups = group_membership(frame,0,'row')[:,:-1]
    date_groups = group_membership(frame,0,'date')[:,:-1]
    constraints = np.vstack([delta,-delta,row_groups,date_groups])
    caps = np.r_[np.full(2*len(RAIN),tolerance),np.full(len(row_groups),.05),np.full(len(date_groups),.20)]
    means = np.ones((1,len(frame)))
    rows = []
    for feature in ['signed_rh_2','rh_vs_solar_2']:
        low = frame['mid_'+feature].to_numpy()
        high = frame['high_'+feature].to_numpy()
        for endpoint,outcome in [('low',low),('high',high),('high_minus_low',high-low)]:
            fits = [linprog(direction*outcome,A_ub=constraints,b_ub=caps,A_eq=means,b_eq=[1],
                            bounds=(0,None),method='highs') for direction in (1,-1)]
            assert (fits[0].success and fits[1].success) or (fits[0].status==fits[1].status==2)
            minimum,maximum = (float(fits[0].fun),float(-fits[1].fun)) if fits[0].success else (np.nan,np.nan)
            rows.append(dict(target=feature,endpoint=endpoint,minimum=minimum,maximum=maximum,
                             feasible=fits[0].success,tolerance_IQR=tolerance,station_day_cap=.05,date_cap=.20))
    return rows


def main():
    source, scale = prepare()
    w = pd.read_csv(BASE/'followup/season_site/湿度过零点_固定窗口定义.csv').iloc[0]
    windows={'signed_windows':((w.left_rh_low,w.left_rh_high),(w.right_rh_low,100)),
             'approach_dip':((70,80),(80,90)), 'leave_dip':((80,90),(90,100))}
    archived = pd.read_csv(OUT/'跨湿度区间_无放回配对清单.csv',parse_dates=['high_date','mid_date'])
    rows=[]
    ranges=[]
    for period,frame in source.items():
        for name,window in windows.items():
            f=subgroup(frame[frame.state.eq(2)],*window,include_right_end=window[1][1]==100)
            all_edges=edges(f,scale)
            matched=archived[archived.period.eq(period)&archived.comparison.eq(name)
                             &archived.scenario.eq('2')&archived.method.eq('matched_core_and_rain')].copy()
            for field in RAIN:
                matched[field]=(matched['high_'+field]-matched['mid_'+field])/scale[field]
            matched=matched.rename(columns={'high_source_excel_row':'high_row','mid_source_excel_row':'mid_row'})
            for set_name,candidates in [('no_replacement',matched),('all_admissible',all_edges)]:
                required={k:exact_balance_minimum_weight(candidates,k) for k in ('row','date')}
                for kind, cap in [('row',None),('row',.10),('row',.05),('date',.20),('date',.10)]:
                    least,eff = certificate(candidates,cap,kind)
                    rows.append(dict(period=period,comparison=name,edge_set=set_name,cap_by=kind,cap=cap,
                                     possible_pairs=len(candidates),high_rows=candidates.high_row.nunique(),
                                     low_rows=candidates.mid_row.nunique(),
                                     high_days=candidates.high_date.nunique(),low_days=candidates.mid_date.nunique(),
                                     min_max_abs_imbalance_IQR=least,certificate_pair_ESS=eff,
                                     exact_minimum_max_weight=required[kind]))
                for tolerance in (.05,.10,.20):
                    ranges.extend(dict(period=period,comparison=name,edge_set=set_name,**row)
                                  for row in attribution_ranges(candidates,tolerance))
    result=pd.DataFrame(rows)
    write_csv(result,OUT/'五项气象精确平衡可行性_线性规划.csv')
    write_csv(pd.DataFrame(ranges),OUT/'受限气象平衡下归因变化范围.csv')
    print(result[(result.period=='holdout_2023_2024')&(result.comparison=='signed_windows')]
          .round(5).to_string(index=False),flush=True)


if __name__=='__main__':
    main()
