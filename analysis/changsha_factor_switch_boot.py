"""Refit the fixed Changsha model and retain grouped weather attributions on held-out dates."""
import json
from model_changsha_pm25_ozone import (ROOT, OUT, SOURCE, TEST_START, FEATURE_GROUPS,
                                      design_matrix, load_records, np, pd, xgb)

DEST = ROOT / 'outputs/changsha_factor_switch'
MET = [name for name in FEATURE_GROUPS if name not in ('年内季节周期', '长期时间趋势')]


def blocks(frame):
    quarter = (frame.Date.dt.month - 3) % 12 // 3
    first = pd.to_datetime(dict(year=frame.custom_year, month=3 + 3*quarter, day=1))
    frame = frame.assign(block=(frame.Date-first).dt.days // 14)
    return [[part.index.to_numpy() for _, part in season.groupby('block')]
            for _, season in frame.groupby(['custom_year', 'get_season'])]


def sample(strata, seed):
    rng = np.random.default_rng(seed)
    return np.concatenate([group[i] for group in strata for i in rng.integers(len(group), size=len(group))])


if __name__ == '__main__':
    DEST.mkdir(exist_ok=True)
    data = load_records(SOURCE)
    x, specs, groups = design_matrix(data)
    cols = specs['weather_o3']
    train = data.Date < TEST_START
    xt = x.loc[train, cols].reset_index(drop=True)
    y = data.loc[train, 'CPM'].to_numpy()
    te = xgb.DMatrix(x.loc[~train, cols], nthread=4)
    tr_blocks = blocks(data[train].reset_index(drop=True))
    te_blocks = blocks(data[~train].reset_index(drop=True))
    meta = json.loads((OUT/'建模元数据.json').read_text('utf8'))['models']['weather_o3']
    archive = DEST / 'weather_block_refits.npz'
    if archive.exists():
        with np.load(archive) as z:
            sh, weights = list(z['sh']), list(z['weights'])
    else:
        sh, weights = [], []
    for i in range(len(sh), 100):
        ix = sample(tr_blocks, 42000+i)
        model = xgb.train(meta['parameters'], xgb.DMatrix(xt.iloc[ix], label=y[ix], nthread=4),
                          num_boost_round=meta['selection']['rounds'])
        model.set_param({'device':'cuda:0'})
        contributions = model.predict(te, pred_contribs=True)
        sh.append(np.column_stack([contributions[:, [cols.index(c) for c in groups[f]]].sum(axis=1) for f in MET]))
        weights.append(np.bincount(sample(te_blocks, 93000+i), minlength=te.num_row()).astype('int16'))
        if (i+1)%10 == 0:
            tmp = archive.with_suffix('.tmp.npz')
            np.savez(tmp, sh=sh, weights=weights, features=MET)
            tmp.replace(archive)
            print('refits', i+1, flush=True)
