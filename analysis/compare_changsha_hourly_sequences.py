"""Test hourly diffusion and weather transitions in chronologically refitted station models."""
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict, dataclass
import hashlib
from itertools import product
import sys

from compare_changsha_site_correction import (
    BASE, CITY, DEST, FESTIVALS, KEYS, ORIGINAL, PAPER, ROUND10, TEST_START, YEARS,
    bootstrap_scores, case_stats, dates_in_year, earlier_reference, historical_risk, input_design,
    json, np, pd, prepare, route_features, scores, threadpool_limits,
)
from compare_changsha_catboost_dynamics import CatBoostRegressor, Pool, replay_ridge
from refine_changsha_pollution_model import fit_anchor


OUT = DEST / 'twelfth_hourly'
REPORT = PAPER / '第十二轮优化'
STEPS = (480, 850, 1200)
SHARES = (.25, .5, .75, 1.)


@dataclass(frozen=True)
class Recipe:
    hourly: bool
    power: float
    tail_weight: float = 0.


RECIPES = {'daily': Recipe(False, .72), 'hourly': Recipe(True, .72),
           'hourly_upper': Recipe(True, .82, .70)}


def daily_hypothesis(source):
    path = ROUND10 / 'hourly_era5_native.csv'
    metadata = json.loads((ROUND10 / 'hourly_era5_native_source.json').read_text('utf-8'))
    assert hashlib.sha256(path.read_bytes()).hexdigest() == metadata['sha256']
    columns = ['valid_time', 'latitude', 'longitude', 'blh', 'u10', 'v10', 't2m', 'd2m', 'msl']
    hours = pd.read_csv(path, usecols=columns, parse_dates=['valid_time'])
    assert len(hours) == metadata['rows'] and np.isfinite(hours[columns[3:]]).all().all()
    clock = pd.to_datetime(hours.valid_time, utc=True).dt.tz_convert('Asia/Shanghai').dt.tz_localize(None)
    hours = hours.assign(local=clock, Date=clock.dt.normalize(), hour=clock.dt.hour)
    site_keys = ['latitude', 'longitude']
    daily_keys = ['Date', *site_keys]
    hours = hours.sort_values([*site_keys, 'local'])
    assert not hours.duplicated(['local', *site_keys]).any()
    assert hours.groupby(site_keys).local.diff().dropna().eq(pd.Timedelta(hours=1)).all()
    assert hours.blh.ge(0).all()
    hours['velocity'] = np.hypot(hours.u10, hours.v10)
    hours['ventilation'] = hours.velocity * hours.blh
    hours['deficit'] = (hours.t2m - hours.d2m).clip(lower=0.)
    hours['pressure'] = hours.msl / 100.
    for name in ['pressure', 't2m', 'u10', 'v10']:
        hours[f'{name}_3h'] = hours.groupby(site_keys)[name].diff(3)
    hours['wind_shift'] = np.hypot(hours.u10_3h, hours.v10_3h)
    hours['pressure_jump'] = hours.pressure_3h.where(hours.t2m_3h < -1.5, 0.).clip(lower=0.)
    hours['weak'] = hours.ventilation.lt(350.)
    hours['shallow'] = hours.blh.lt(150.)
    hours['fast_inflow'] = hours.v10.lt(-3.)
    hours['humid_shallow'] = hours.deficit.lt(2.) & hours.shallow
    first = source.Date.min() - pd.Timedelta(days=1)
    hours = hours.loc[hours.Date.between(first, source.Date.max())].sort_values([*daily_keys, 'hour'])
    groups = hours.groupby(daily_keys, sort=True)
    assert groups.size().eq(24).all()
    result = groups.agg(
        poor_ventilation_hours=('weak', 'sum'), shallow_hours=('shallow', 'sum'),
        humid_shallow_hours=('humid_shallow', 'sum'), northerly_flow_hours=('fast_inflow', 'sum'),
        max_wind_reorganization=('wind_shift', 'max'), max_pressure_temperature_transition=('pressure_jump', 'max'),
        temperature_range=('t2m', lambda x: x.max() - x.min()),
        boundary_layer_range=('blh', lambda x: x.max() - x.min()),
        max_pressure_fall=('pressure_3h', 'min'), max_pressure_rise=('pressure_3h', 'max'),
    )
    result['low_ventilation'] = groups.ventilation.quantile(.10)
    v = groups[['u10', 'v10', 'velocity']].mean()
    result['wind_direction_persistence'] = np.hypot(v.u10, v.v10) / v.velocity.clip(lower=.01)
    weak = hours.weak.to_numpy().reshape(-1,24)
    longest = np.zeros(len(weak), dtype=int)
    run = longest.copy()
    for current in weak.T:
        run = np.where(current, run+1, 0)
        longest = np.maximum(longest, run)
    result['max_consecutive_low_ventilation_hours'] = longest
    assert (result.max_consecutive_low_ventilation_hours <= result.poor_ventilation_hours).all()
    for name, select in [('night', hours.hour.between(0, 6)), ('afternoon', hours.hour.between(12, 17)),
                         ('evening', hours.hour.between(18, 23))]:
        subgroup = hours.loc[select].groupby(daily_keys)
        aggreg = subgroup[['blh','ventilation','deficit','pressure','v10']].mean().add_prefix(f'{name}_')
        result = result.join(aggreg)
    result['boundary_layer_growth'] = result.afternoon_blh - result.night_blh
    result['boundary_layer_collapse'] = result.afternoon_blh - result.evening_blh
    result['pressure_change_day'] = result.evening_pressure - result.night_pressure
    result['pressure_change_overnight'] = result.night_pressure - result.groupby(level=site_keys).evening_pressure.shift(1)
    result['north_wind_change_overnight'] = result.night_v10 - result.groupby(level=site_keys).evening_v10.shift(1)
    aligned = source[['Date','Lat','Lon']].assign(latitude=source.Lat.mul(4).round().div(4),
                                               longitude=source.Lon.mul(4).round().div(4))
    result = result.add_prefix('hourly_seq_')
    x = aligned.join(result, on=daily_keys, validate='m:1')[result.columns].astype('float32')
    assert x.index.equals(source.index) and not x.isna().any().any()
    checks = dict(archive_sha256=metadata['sha256'], archive_snapshot=metadata['snapshot_id'],
                  rows=len(source), weather_grids=len(metadata['grid']), matched_weather_dates=source.Date.nunique(),
                  minimum_hours_per_grid_date=24, timezone='Asia/Shanghai', utc_source=True,
                  feature_columns=x.columns.tolist())
    (OUT / 'hourly_alignment.json').write_text(json.dumps(checks, indent=2), encoding='utf-8')
    return x


def choices_for(x, hourly, ridge):
    full = x.join(hourly)
    assert full.columns.is_unique and 'CPM' not in full
    return {False:(x, ridge), True:(full, [*ridge, 'hourly_seq_low_ventilation', 'hourly_seq_night_deficit',
                                            'hourly_seq_pressure_change_overnight'])}


def fit(data, x, columns, train, recipe, rounds):
    actual = data.CPM.to_numpy(dtype=float)
    labels = (actual + 1.)**recipe.power
    upper = np.quantile(actual[train], .9)
    weights = 1. + recipe.tail_weight * np.clip((actual[train] - upper) / upper, 0., 2.)
    weights /= weights.mean()
    anchor, metadata = fit_anchor(x, labels, train, weights, columns=columns)
    model = CatBoostRegressor(iterations=rounds, depth=5, l2_leaf_reg=9., learning_rate=.075,
                              random_seed=20261125, thread_count=3, loss_function='RMSE',
                              allow_writing_files=False, verbose=False, bootstrap_type='Bernoulli',
                              subsample=.88, rsm=.90, border_count=48)
    model.fit(Pool(x.loc[train], label=(labels-anchor)[train], weight=weights))
    return model, anchor, metadata


def estimate(model, anchor, x, valid, recipe, step):
    residual = model.predict(x.loc[valid], ntree_end=step, thread_count=3)
    return np.maximum(1., residual + anchor[valid])**(1./recipe.power) - 1.


def fold(data, raw_design, designs, base, risk, city_choice, recipe_name, year):
    train = data.Date.lt(pd.Timestamp(year,3,1)).to_numpy()
    valid = dates_in_year(data, year)
    assert data.Date[train].max() < data.Date[valid].min() and data.Date[valid].max() < TEST_START
    p90 = np.quantile(data.CPM[train], .9)
    old = route_features(base[valid].to_numpy(), risk[valid].to_numpy(), p90, city_choice.floor,
                         city_choice.amount, city_choice['mode'])
    if recipe_name == CITY:
        return [dict(year=year, recipe=CITY, step=0, share=0.,
                     **scores(data, raw_design, valid, train, old, p90))]
    recipe = RECIPES[recipe_name]
    x, cols = designs[recipe.hourly]
    model, anchor, _ = fit(data, x, cols, train, recipe, STEPS[-1])
    rows = []
    for step in STEPS:
        fresh = estimate(model, anchor, x, valid, recipe, step)
        for share in SHARES:
            pred = old + share * (fresh - old)
            rows.append(dict(year=year, recipe=recipe_name, step=step, share=share,
                             **scores(data, raw_design, valid, train, pred, p90)))
    return rows


def select(data):
    mean = data.drop(columns='year').groupby(['recipe','step','share'],as_index=False).mean(numeric_only=True)
    ref = mean.loc[mean.recipe.eq(CITY)].iloc[0]
    archive = pd.read_csv(ORIGINAL/'locked_candidate.csv').iloc[0]
    for name in ('RMSE','P90_RMSE','rise_date_MAE'):
        np.testing.assert_allclose(ref[name], archive[name], rtol=0, atol=1e-9)
    mean['passes'] = (mean.RMSE <= ref.RMSE + .035) & (mean.MAE <= ref.MAE + .055)
    mean['passes'] &= (mean.P90_RMSE <= ref.P90_RMSE + .15) & (mean.ordinary_P90_RMSE <= ref.ordinary_P90_RMSE + .15)
    mean['passes'] &= (mean.rise_date_MAE <= ref.rise_date_MAE + .60) & (mean.fall_date_MAE <= ref.fall_date_MAE + .50)
    mean['loss'] = mean.RMSE + .13 * mean.rise_date_MAE + .08 * mean.ordinary_P90_RMSE
    hourly = mean[mean.recipe.str.startswith('hourly')].sort_values(['passes','loss'],ascending=[False,True]).iloc[0]
    optimum = mean[mean.recipe.str.startswith('hourly')].sort_values(['RMSE','P90_RMSE']).iloc[0]
    candidates = {'hourly_sequence':hourly, 'hourly_sequence_accuracy':optimum}
    if hourly.equals(optimum):
        candidates.pop('hourly_sequence_accuracy')
    candidates['daily_control'] = mean[mean.recipe.eq('daily')].sort_values(['passes','loss'],ascending=[False,True]).iloc[0]
    return mean, candidates


def run_late(data, design, designs, options, frame):
    train = data.Date.lt(TEST_START).to_numpy()
    valid = ~train
    static = frame[CITY].to_numpy()
    verification = {}
    for name, chosen in options.items():
        recipe = RECIPES[chosen.recipe]
        x, cols = designs[recipe.hourly]
        step = int(chosen.step)
        model, anchor, meta = fit(data, x, cols, train, recipe, step)
        raw = estimate(model, anchor, x, valid, recipe, step)
        path = OUT / f'{name}.cbm'
        model.save_model(str(path))
        (OUT / f'{name}.json').write_text(json.dumps(dict(recipe=asdict(recipe), anchor=meta,
            features=x.columns.tolist(), blend=float(chosen.share), iterations=step), indent=2), encoding='utf-8')
        reloaded = CatBoostRegressor()
        reloaded.load_model(str(path))
        reconstructed = reloaded.predict(x.loc[valid], thread_count=3) + replay_ridge(x.loc[valid], meta)
        replay = np.maximum(reconstructed, 1.)**(1./recipe.power)-1.
        np.testing.assert_allclose(replay,raw,rtol=0,atol=1e-10)
        frame[name] = static + chosen.share * (raw-static)
        verification[name] = dict(train_records=int(train.sum()), validated_records=int(valid.sum()),
                                  replay_max=float(np.abs(raw-replay).max()))
    frame.to_csv(OUT/'predictions.csv', index=False, encoding='utf-8-sig')
    (OUT/'replay_verification.json').write_text(json.dumps(verification, indent=2), encoding='utf-8')
    names = [CITY, BASE, *options]
    peak = np.quantile(data.CPM[train],.9)
    limits = bootstrap_scores(frame, names, peak)
    season = frame.Date.isin(pd.concat([FESTIVALS + pd.Timedelta(days=i) for i in (-1,0,1)]))
    regular = bootstrap_scores(frame.loc[~season].reset_index(drop=True), names, peak)
    limits = pd.concat([limits.assign(date_filter='全部日期'),regular.assign(date_filter='排除春节邻日')])
    limits.to_csv(REPORT/'第十二轮_小时过程_同样本验证.csv', index=False, encoding='utf-8-sig')
    y = frame.CPM.to_numpy()
    change = y - design.hist_CPM_lag1[valid].to_numpy(dtype=float)
    high = y>=peak
    masks = {'高浓度骤升':high&(change>70.), '非春节邻日骤升':high&(change>70.)&~season,
             '高浓度骤降':high&(change< -30.), '实测200及以上':y>=200.}
    case = pd.DataFrame([case_stats(frame,mask,label,model,reference=CITY)
                         for label,mask in masks.items() for model in names])
    case.to_csv(REPORT/'第十二轮_小时过程_事件误差.csv', index=False, encoding='utf-8-sig')
    print(limits[limits.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)
    print(case.round(5).to_string(index=False),flush=True)


def fit_matched_control():
    data, weather, *_ = prepare()
    _, _, designs = input_design(data, weather)
    x, columns = designs[True]
    frozen = pd.read_csv(OUT/'frozen_candidates.csv').set_index('model').loc['hourly_sequence']
    spec = RECIPES[frozen.recipe]
    recipe = Recipe(False, spec.power, spec.tail_weight)
    valid = data.Date.ge(TEST_START).to_numpy()
    comparison = pd.read_csv(OUT/'predictions.csv',parse_dates=['Date'],float_precision='round_trip')
    pd.testing.assert_frame_equal(comparison[KEYS],data.loc[valid,KEYS].reset_index(drop=True),check_dtype=False)
    rounds = int(frozen.step)
    model, anchor, details = fit(data,x,columns,~valid,recipe,rounds)
    out = OUT.with_name('twelfth_matched_daily')
    out.mkdir(parents=True,exist_ok=True)
    path = out/'daily_matched.cbm'
    model.save_model(str(path))
    values = estimate(model,anchor,x,valid,recipe,rounds)
    saved = CatBoostRegressor()
    saved.load_model(str(path))
    latent = saved.predict(x.loc[valid],thread_count=3) + replay_ridge(x.loc[valid],details)
    replay = np.maximum(latent,1.)**(1./recipe.power)-1.
    np.testing.assert_allclose(replay,values,rtol=0,atol=1e-10)
    anchor = comparison[CITY].to_numpy()
    comparison['daily_matched'] = anchor+frozen.share*(values-anchor)
    comparison.to_csv(out/'predictions.csv',index=False,encoding='utf-8-sig')
    (out/'daily_matched.json').write_text(json.dumps(dict(recipe=asdict(recipe),rounds=rounds,blend=frozen.share,
        anchor=details,replay_max=float(np.abs(replay-values).max())),indent=2),encoding='utf-8')
    peak = np.quantile(data.CPM[~valid],.9)
    rows = bootstrap_scores(comparison,['daily_matched','hourly_sequence'],peak)
    rows.to_csv(REPORT/'第十二轮_小时信息_同配置对照.csv',index=False,encoding='utf-8-sig')
    print(rows[rows.scope.isin(['全部','训练期P90以上'])].round(5).to_string(index=False),flush=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    REPORT.mkdir(parents=True, exist_ok=True)
    data, weather, *_ = prepare()
    _, _, old = input_design(data, weather)
    design, ridge = old[True]
    city_choice = pd.read_csv(ORIGINAL/'locked_candidate.csv').iloc[0]
    base = earlier_reference(data, design)
    risk, previous, _ = historical_risk(data, design, design.hist_CPM_lag1.to_numpy(), city_choice)
    choices = choices_for(design, daily_hypothesis(data), ridge)
    valid = data.Date.ge(TEST_START)
    pd.testing.assert_frame_equal(previous[KEYS], data.loc[valid, KEYS].reset_index(drop=True), check_dtype=False)
    assert len(previous) == valid.sum() == 7304
    (OUT/'protocol.json').write_text(json.dumps(dict(
        early_years=YEARS, iterations=STEPS, weights=SHARES, designs={k:asdict(v) for k,v in RECIPES.items()},
        date='Last assessment uses the previously inspected 2023-03 to 2025-02 archive.',
        strategy='Select overall accuracy and event-guarded blends in older years. Target is the original station-day PM.',
    ),indent=2),encoding='utf-8')
    rows = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(fold,data,design,choices,base,risk,city_choice,r,y)
                for r,y in product((CITY,*RECIPES),YEARS)]
        for index, job in enumerate(as_completed(jobs),1):
            rows.extend(job.result())
            if index%4==0:
                print('小时过程模型逐年验证',index,'/',len(jobs),flush=True)
    annual = pd.DataFrame(rows)
    ranked, locked = select(annual)
    annual.to_csv(REPORT/'第十二轮_小时过程_逐年验证.csv',index=False,encoding='utf-8-sig')
    ranked.to_csv(REPORT/'第十二轮_小时过程_候选汇总.csv',index=False,encoding='utf-8-sig')
    frozen = pd.DataFrame([dict(model=name,**props.to_dict()) for name,props in locked.items()])
    frozen.to_csv(OUT/'frozen_candidates.csv',index=False,encoding='utf-8-sig')
    print('早期选定方案',frozen.round(4).to_string(index=False),flush=True)
    run_late(data, design, choices, locked, previous)


if __name__ == '__main__':
    with threadpool_limits(limits=1):
        if sys.argv[1:] == ['--matched-daily']:
            fit_matched_control()
        else:
            main()
