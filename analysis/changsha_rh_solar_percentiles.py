"""Compare RH and solar SHAP magnitudes at equally ranked levels of each variable."""
from changsha_factor_switch import DEST, KEY, OOF, OUT, ROOT, STATES, TEST_START, joined, np, pd, roots

EXPORT = ROOT / ('00_论文工作台/03_实验结果/01_长沙/04_扩散与PM四情景/'
                 '其他因子阈值筛查/核验数据')
FACTORS = ['相对湿度', '太阳辐射']
RAW = ['Day_RH', 'Day_SSR']
N_DRAWS = 100


def curve(frame, reference, count, contrib, draws=None, weights=None):
    centers = (np.arange(count) + .5) / count
    mean = np.full((count, 2), np.nan)
    sims = np.full((N_DRAWS, count, 2), np.nan)
    n = np.zeros((count, 2), dtype=int)
    days = n.copy()
    for j, field in enumerate(RAW):
        edges = np.quantile(reference[field], np.arange(1, count) / count)
        assert np.all(np.diff(edges) > 0), f'Repeated {field} bin boundaries'
        bins = np.searchsorted(edges, frame[field])
        for b in range(count):
            mask = bins == b
            n[b, j] = mask.sum()
            days[b, j] = frame.loc[mask, 'Date'].nunique()
            if n[b, j] < 30 or days[b, j] < 10:
                continue
            mean[b, j] = contrib[mask, j].mean()
            if draws is not None:
                w = weights[:, mask]
                den = w.sum(axis=1)
                sims[:, b, j] = (w * draws[:, mask, j]).sum(axis=1) / np.where(den, den, np.nan)
    return centers, mean, sims, n, days


def pair_roots(grid):
    return roots(grid[0], grid[1][:, 0] - grid[1][:, 1])


def main():
    labels = pd.read_csv(STATES, parse_dates=['Date'])
    old = joined(OOF, labels).loc[lambda t: t.Date < TEST_START]
    recent = joined(OUT / '测试集_SHAP_weather_o3.csv', labels)
    gases = joined(OUT / '测试集_SHAP_gases_o3.csv', labels)
    assert len(recent) == 7304 and len(old) == 17670 and recent[KEY].equals(gases[KEY])
    measurements = labels.set_index(KEY)[['Day_SSR']]
    for frame in (old, recent, gases):
        frame['Day_SSR'] = measurements.reindex(pd.MultiIndex.from_frame(frame[KEY])).Day_SSR.to_numpy()
        assert np.isfinite(frame[RAW].to_numpy()).all()
    with np.load(DEST / 'weather_block_refits.npz') as z:
        names = list(z['features'])
        draws = np.abs(z['sh'][:, :, [names.index(f) for f in FACTORS]])
        weights = z['weights']
    assert draws.shape == (N_DRAWS, len(recent), 2)
    rows, knots, crossings = [], [], []
    for state in range(1, 5):
        old_sub = old[old.state.eq(state)]
        mask = recent.state.eq(state).to_numpy()
        test = recent[mask]
        alt = gases[mask]
        c_abs = test[FACTORS].abs().to_numpy()
        base = curve(test, old_sub, 10, c_abs, draws[:, mask, :], weights[:, mask])
        early = curve(old_sub, old_sub, 10, old_sub[FACTORS].abs().to_numpy())
        variants = [curve(test, old_sub, n, c_abs) for n in (8, 12)]
        variants.append(curve(alt, old_sub, 10, alt[FACTORS].abs().to_numpy()))
        x, means, sims, n, days = base

        def raw_at(q):
            return np.quantile(old_sub[RAW].to_numpy(), q, axis=0)

        for q in np.arange(.1, 1, .2):
            rh, ssr = raw_at(q)
            knots.append(dict(state=state, percentile=q*100, humidity=rh, solar=ssr))
        diff = means[:, 0] - means[:, 1]
        simdiff = sims[:, :, 0] - sims[:, :, 1]
        for i, q in enumerate(x):
            rh, ssr = raw_at(q)
            bs = simdiff[:, i]
            lo, hi = np.nanquantile(bs, [.025, .975]) if np.isfinite(bs).sum() >= 95 else [np.nan, np.nan]
            rows.append(dict(state=state, percentile=q*100, humidity=rh, solar=ssr,
                             humidity_shap=means[i, 0], solar_shap=means[i, 1],
                             humidity_n=n[i, 0], solar_n=n[i, 1], humidity_days=days[i, 0],
                             solar_days=days[i, 1], diff=diff[i], diff_lo=lo, diff_hi=hi))
        observed = pair_roots(base)
        for index, (i, direction, q) in enumerate(observed):
            low = x[max(0, i-1)]
            high = x[min(len(x)-1, i+2)]
            if index:
                low = max(low, (observed[index-1][2]+q)/2)
            if index+1 < len(observed):
                high = min(high, (observed[index+1][2]+q)/2)

            def matches(candidates):
                return [p for _, sign, p in candidates if sign == direction and low <= p <= high]

            samples = []
            for replicate in simdiff:
                match = matches(roots(x, replicate))
                if match:
                    samples.append(min(match, key=lambda p: abs(p-q)))
            lo, hi = np.quantile(samples, [.025, .975]) if samples else [np.nan, np.nan]
            rh, ssr = raw_at(q)
            supported = [
                np.isfinite(simdiff[:, u]).sum() >= 95
                and np.nanquantile(sign*simdiff[:, u], .025)>0
                for u, sign in [(i, -direction), (i+1, direction)]
            ]
            past = bool(matches(pair_roots(early)))
            sens = [bool(matches(pair_roots(grid))) for grid in variants]
            stable = len(samples) >= 80 and all(sens) and past and all(supported)
            crossings.append(dict(state=state, percentile=q*100, humidity=rh, solar=ssr,
                                  strength=np.interp(q, x[i:i+2], means[i:i+2, 0]),
                                  before='太阳辐射' if direction>0 else '相对湿度',
                                  after='相对湿度' if direction>0 else '太阳辐射',
                                  n_refits=len(samples), conditional_lo=lo*100, conditional_hi=hi*100,
                                  earlier_period=int(past), eight_bins=int(sens[0]),
                                  twelve_bins=int(sens[1]), other_model=int(sens[2]),
                                  opposite_supported_signs=int(all(supported)), stable=int(stable)))
    crossing_columns = ['state','percentile','humidity','solar','strength','before','after',
                        'n_refits','conditional_lo','conditional_hi','earlier_period','eight_bins',
                        'twelve_bins','other_model','opposite_supported_signs','stable']
    for records, name, columns in [(rows,'湿度与辐射双轴曲线.csv',None),
                                   (knots,'湿度与辐射双轴刻度.csv',None),
                                   (crossings,'湿度与辐射交点核验.csv',crossing_columns)]:
        pd.DataFrame(records, columns=columns).to_csv(EXPORT / name, index=False, encoding='utf-8-sig')
    print(pd.DataFrame(crossings, columns=crossing_columns).to_string(index=False))


if __name__ == '__main__':
    main()
