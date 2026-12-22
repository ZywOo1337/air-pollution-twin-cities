"""Put all four scenarios on the same observed O3 intervals."""
from changsha_factor_switch import ROOT, STATES, OUT, KEY, joined, pd, np

OUTPUT = ROOT / ('00_论文工作台/03_实验结果/01_长沙/04_扩散与PM四情景/'
                 '其他因子阈值筛查/核验数据/统一O3区间作图数据.csv')
ARCHIVE = ROOT / 'outputs/changsha_new_thresholds_20261120/pairs/gas_refits.npz'
# The edges reproduce the two intervals in the post-hoc check and extend them by the same width.
EDGES = np.r_[-np.inf, np.arange(10, 227, 24), np.inf]


def main():
    labels = pd.read_csv(STATES, parse_dates=['Date'])
    shap_path = OUT / '测试集_SHAP_gases_o3.csv'
    test = joined(shap_path, labels)
    original_keys = pd.read_csv(shap_path, usecols=KEY, parse_dates=['Date'])[KEY]
    assert len(test) == 7304 and original_keys.equals(test[KEY])
    with np.load(ARCHIVE) as archive:
        names = list(archive['features'])
        sh = archive['sh'][:, :, [names.index('CO'), names.index('O₃')]]
        weights = archive['weights']
    assert sh.shape == (100, len(test), 2)
    assert weights.shape == sh.shape[:2]
    diff = np.abs(sh[:, :, 1]) - np.abs(sh[:, :, 0])
    bands = pd.cut(test.CO3, EDGES, labels=False).to_numpy()
    result = []
    for state in range(1, 5):
        for b, (lo, hi) in enumerate(zip(EDGES, EDGES[1:])):
            mask = test.state.eq(state).to_numpy() & (bands == b)
            num_dates = test.loc[mask, 'Date'].nunique()
            n = int(mask.sum())
            show = n >= 30 and num_dates >= 10
            midpoint = (lo + hi) / 2 if np.isfinite([lo, hi]).all() else hi - 12 if np.isfinite(hi) else lo + 12
            co, ozone = test.loc[mask, ['CO', 'O₃']].abs().mean().to_numpy()
            w = weights[:, mask]
            denom = w.sum(axis=1)
            boot = (w * diff[:, mask]).sum(axis=1) / np.where(denom, denom, np.nan)
            valid_boot = np.isfinite(boot).sum()
            low, high = np.nanquantile(boot, [.025, .975]) if show and valid_boot >= 95 else [np.nan, np.nan]
            result.append(dict(state=state, ozone_left=lo, ozone_right=hi, x=midpoint, records=n,
                               dates=num_dates, show=int(show), CO=co, O3=ozone, difference=ozone-co,
                               lower=low, upper=high, bootstrap_draws=valid_boot))
    table = pd.DataFrame(result)
    assert table.records.sum() == len(test)
    assert (table.loc[table.ozone_left.eq(154), 'show'] == 1).all()
    table.to_csv(OUTPUT, index=False, encoding='utf-8-sig')
    print(table.loc[table.ozone_left.eq(154), ['state','records','dates','difference','lower','upper']].round(2).to_string(index=False))


if __name__ == '__main__':
    main()
