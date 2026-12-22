"""Reproduce Changsha's four observed states and test a meteorology-only K-means alternative."""

import hashlib
import json

from model_changsha_pm25_ozone import ROOT, SOURCE, TEST_START, load_records, np, pd, write_csv
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits


DEST = ROOT / 'outputs/changsha_four_states_threshold_20261130'
OLD = ROOT / 'outputs/changsha_four_states_20261120'
MATCH = ROOT / 'outputs/changsha_xgb_optimization_fixed_holdout/twelfth_protected_blend/predictions.csv'
GROUPS = ['Site', 'get_season']
KEYS = ['source_excel_row', 'Site', 'Date']
LABELS = {
    1: '扩散较好、PM₂.₅偏高', 2: '扩散较好、PM₂.₅偏低',
    3: '扩散较差、PM₂.₅偏高', 4: '扩散较差、PM₂.₅偏低',
}


def reference_cuts(data, train):
    return data.loc[train].groupby(GROUPS).agg(
        vc50=('VC10', 'median'), pm50=('CPM', 'median'), reference_n=('CPM', 'size'),
    ).reset_index()


def label(good, high):
    return 1 + 2 * (~good).astype('int8') + (~high).astype('int8')


def verify_archive(data, train, cuts):
    prior = pd.read_csv(OLD / '全部站点日四情景.csv', parse_dates=['Date'], float_precision='round_trip')
    held = pd.read_csv(MATCH, parse_dates=['Date'], float_precision='round_trip')
    assigned = data.loc[~train].reset_index(drop=True)
    pd.testing.assert_frame_equal(data[KEYS], prior[KEYS])
    pd.testing.assert_frame_equal(assigned[KEYS], held[KEYS])
    np.testing.assert_array_equal(data.state, prior.state)
    np.testing.assert_array_equal(assigned.state, held.state)
    for field in ('CPM', 'CO3'):
        np.testing.assert_array_equal(assigned[field], held[field])
    thresholds = pd.read_csv(OLD / '本站同季训练期界线.csv', float_precision='round_trip')
    pd.testing.assert_frame_equal(cuts[GROUPS], thresholds[GROUPS])
    np.testing.assert_allclose(cuts[['vc50', 'pm50', 'reference_n']], thresholds[['vc50', 'pm50', 'reference_n']],
                               rtol=1e-13, atol=1e-12)


def meteorology_only(data, train):
    weather = data[GROUPS].assign(
        log_ws=np.log1p(data.Wind_speed), log_blh=np.log1p(data.Day_BLH),
    )
    fields = ['log_ws', 'log_blh']
    past = weather.loc[train].groupby(GROUPS)[fields].median()
    centered = weather[fields] - weather.join(past, on=GROUPS, rsuffix='_center')[[f'{f}_center' for f in fields]].set_axis(fields, axis=1)
    with threadpool_limits(limits=2):
        scaler = StandardScaler().fit(centered.loc[train])
        values = scaler.transform(centered)
        model = KMeans(n_clusters=2, n_init=30, random_state=20261130).fit(values[train])
        cluster = model.predict(values)
        separation = silhouette_score(values[train], cluster[train], sample_size=2500, random_state=20261130)
    median_vc = data.loc[train, 'VC10'].groupby(cluster[train]).median()
    good_code = int(median_vc.idxmax())
    good = cluster == good_code
    diagnostics = pd.DataFrame(model.cluster_centers_, columns=['wind_center_z', 'BLH_center_z'])
    diagnostics.insert(0, 'Kmeans_cluster', diagnostics.index)
    diagnostics['dispersion_group'] = np.where(diagnostics.Kmeans_cluster.eq(good_code), '扩散较好', '扩散较差')
    diagnostics['training_median_VC_m2_s'] = diagnostics.Kmeans_cluster.map(median_vc)
    write_csv(diagnostics, DEST / '四情景_Kmeans扩散簇中心.csv')
    return good, float(separation)


def describe(data, train, alternative):
    groups, confusion = [], []
    for phase, subset in [('全期', data), ('训练期', data.loc[train]), ('留出期', data.loc[~train])]:
        for name, field in [('通风中位数', 'state'), ('气象K-means敏感性', 'state_kmeans')]:
            for state, sample in subset.groupby(field, sort=True):
                groups.append(dict(
                    dispersion_method=name, period=phase, state=state, state_name=LABELS[state],
                    records=len(sample), percent=100 * len(sample) / len(subset), dates=sample.Date.nunique(),
                    stations=sample.Site.nunique(), wind_mean_m_s=sample.Wind_speed.mean(),
                    BLH_mean_m=sample.Day_BLH.mean(), VC_mean_m2_s=sample.VC10.mean(),
                    PM25_mean_original=sample.CPM.mean(), O3_mean_original=sample.CO3.mean(),
                    RH_mean_pct=sample.Day_RH.mean(), SSR_mean_original=sample.Day_SSR.mean(),
                    SSR_mean_W_m2_inferred=sample.Day_SSR.mean() / 3600,
                    PM25_median_original=sample.CPM.median(), VC_median_m2_s=sample.VC10.median(),
                ))
        for (main, other), count in subset.groupby(['state', 'state_kmeans']).size().items():
            confusion.append(dict(period=phase, main_state=main, kmeans_state=other, records=count))
    write_csv(pd.DataFrame(groups), DEST / '四情景_样本及气象与污染物平均值.csv')
    write_csv(pd.DataFrame(confusion), DEST / '四情景_通风指标与Kmeans交叉核对.csv')
    count = data.groupby(['Site', 'get_season', 'period', 'state']).size().rename('records').reset_index()
    write_csv(count, DEST / '四情景_按站点季节和期间样本数.csv')
    check = pd.DataFrame(groups)
    print(check.loc[check.period.eq('留出期'), ['dispersion_method', 'state', 'records', 'wind_mean_m_s',
        'BLH_mean_m', 'PM25_mean_original', 'O3_mean_original', 'RH_mean_pct', 'SSR_mean_W_m2_inferred']]
          .round(3).to_string(index=False), flush=True)
    return float(adjusted_rand_score(data.loc[~train, 'state'], alternative[~train]))


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    data = load_records(SOURCE)
    train = data.Date.lt(TEST_START)
    assert train.sum() == 28342 and (~train).sum() == 7304
    data['VC10'] = data.Wind_speed * data.Day_BLH
    cuts = reference_cuts(data, train)
    assert len(cuts) == 40
    data = data.join(cuts.set_index(GROUPS), on=GROUPS, validate='m:1')
    assert data[['vc50', 'pm50']].notna().all().all()
    high = data.CPM.gt(data.pm50)
    good = data.VC10.ge(data.vc50)
    data['state'] = label(good, high)
    data['state_name'] = data.state.map(LABELS)
    data['period'] = np.where(train, '训练期', '留出期')
    verify_archive(data, train, cuts)
    alternative_good, score = meteorology_only(data, train)
    data['state_kmeans'] = label(alternative_good, high)
    ari = describe(data, train, data.state_kmeans.to_numpy())
    assert set(data.state) == set(data.state_kmeans) == {1, 2, 3, 4}
    assert data.loc[~train].groupby('state').size().tolist() == [742, 3097, 1353, 2112]
    export = [*KEYS, 'get_season', 'custom_year', 'period', 'CPM', 'CO3', 'Wind_speed', 'Day_BLH', 'Day_RH',
              'Day_SSR', 'VC10', 'vc50', 'pm50', 'Regime_code', 'state', 'state_name', 'state_kmeans']
    data[export].to_csv(DEST / '四情景_逐站点日分组.csv', index=False, encoding='utf-8-sig')
    write_csv(cuts, DEST / '四情景_训练期按站季界线.csv')
    metadata = dict(
        source=str(SOURCE), sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(), stations=data.Site.nunique(),
        train_station_days=int(train.sum()), heldout_station_days=int((~train).sum()),
        train_end=str(data.loc[train, 'Date'].max().date()), heldout_start=str(TEST_START.date()),
        heldout_end=str(data.Date.max().date()), matching_all_previous_state_assignments=bool(len(data)),
        assignment='各站各季训练期中位数。通风指标=合成风速×边界层高度。达到通风中位数归较好，超过PM₂.₅中位数归偏高。',
        outcome='实测PM₂.₅仅用于标签与事后分层。类别用于解释留出预测和敏感性比较。',
        kmeans='log(1+风速)、log(1+边界层高度)扣除训练期本站同季中位数，再按训练期全样本标准化。固定两簇，以训练期通风中位数区分扩散两级，再与同一PM划线组成四情景。',
        training_kmeans_silhouette_2500=score,
        heldout_dispersion_agreement=float(np.mean(good[~train] == alternative_good[~train])),
        heldout_four_state_adjusted_rand=ari,
        SSR_conversion='Day_SSR/3600 为前期与公开ERA5小时净短波辐射抽核支持的近似日平均通量。原表口径保留。',
    )
    (DEST / '四情景_分组核验.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(metadata, ensure_ascii=False, indent=2), flush=True)


if __name__ == '__main__':
    main()
