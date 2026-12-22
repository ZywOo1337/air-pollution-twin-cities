"""Compare the two weather contributions within a common humidity or radiation bin."""
from changsha_rh_solar_percentiles import (
    DEST, EXPORT, FACTORS, KEY, N_DRAWS, OOF, OUT, RAW, STATES, TEST_START, joined, np, pd, roots
)


def summarize(frame, field, bounds, transform, boot=None, weight=None):
    cells = np.searchsorted(bounds, frame[field])
    sh = transform(frame[FACTORS].to_numpy())
    out = []
    reps = np.full((len(bounds)+1, N_DRAWS), np.nan)
    for j in range(len(bounds)+1):
        mask = cells == j
        n = mask.sum()
        dates = frame.loc[mask, 'Date'].nunique()
        x = frame.loc[mask, field].median() if n else np.nan
        supported = n >= 30 and dates >= 10
        rh, solar = sh[mask].mean(axis=0) if supported else [np.nan]*2
        lower = upper = np.nan
        if supported and boot is not None:
            w = weight[:, mask]
            d = boot[:, mask, 0]-boot[:, mask, 1]
            den = w.sum(axis=1)
            reps[j] = (w*d).sum(axis=1)/np.where(den, den, np.nan)
            if np.isfinite(reps[j]).sum() >= 95:
                lower, upper = np.nanquantile(reps[j], [.025, .975])
        out.append(dict(x=x, n=n, dates=dates, humidity=rh, radiation=solar,
                        diff=rh-solar, diff_lo=lower, diff_hi=upper))
    return pd.DataFrame(out), reps


def main():
    labels = pd.read_csv(STATES, parse_dates=['Date'])
    old = joined(OOF, labels).loc[lambda t:t.Date<TEST_START]
    test = joined(OUT/'测试集_SHAP_weather_o3.csv', labels)
    other = joined(OUT/'测试集_SHAP_gases_o3.csv', labels)
    ids = pd.read_csv(OUT/'测试集_SHAP_weather_o3.csv', usecols=KEY, parse_dates=['Date'])[KEY]
    assert len(test)==7304 and len(old)==17670 and test[KEY].equals(other[KEY]) and test[KEY].equals(ids)
    for frame in (old, test, other):
        frame['Day_SSR'] = labels.set_index(KEY).Day_SSR.reindex(pd.MultiIndex.from_frame(frame[KEY])).to_numpy()
        assert np.isfinite(frame[RAW].to_numpy()).all()
    with np.load(DEST/'weather_block_refits.npz') as z:
        features = list(z['features'])
        sh = z['sh'][:, :, [features.index(f) for f in FACTORS]]
        weight = z['weights']
    assert sh.shape == (N_DRAWS, len(test), 2) and weight.shape == sh.shape[:2]
    all_curves, all_crossings = [], []
    for state in range(1, 5):
        past = old[old.state.eq(state)]
        mask = test.state.eq(state).to_numpy()
        recent, alt = test[mask], other[mask]
        for field in RAW:
            edges = {m:np.unique(np.quantile(past[field], np.arange(1,m)/m)) for m in (8,10,12)}
            for form, transform in [('magnitude',np.abs), ('signed',np.asarray)]:
                original, reps = summarize(recent, field, edges[10], transform,
                                           transform(sh[:,mask,:]), weight[:,mask])
                all_curves.extend(original.assign(state=state, axis=field, form=form).to_dict('records'))
                x = original.x.to_numpy()
                choices = roots(x, original['diff'].to_numpy())
                if not choices:
                    continue
                versions = [(past,10), (recent,8), (recent,12), (alt,10)]
                alternate = [summarize(f, field, edges[m], transform)[0] for f,m in versions]
                alternate = [roots(g.x.to_numpy(), g['diff'].to_numpy()) for g in alternate]
                for u,(j,d,at) in enumerate(choices):
                    left = x[max(0,j-1)]
                    right = x[min(len(x)-1,j+2)]
                    if u:
                        left = max(left,(at+choices[u-1][2])/2)
                    if u+1<len(choices):
                        right = min(right,(at+choices[u+1][2])/2)

                    def matches(r):
                        return [v for _,sign,v in r if sign==d and left<=v<=right]

                    points = [matches(roots(x, r)) for r in reps.T]
                    kept = [min(hits, key=lambda v:abs(v-at)) for hits in points if hits]
                    ci = np.quantile(kept,[.025,.975]) if kept else [np.nan,np.nan]
                    same_direction = [bool(matches(r)) for r in alternate]
                    lrow, rrow = original.iloc[j], original.iloc[j+1]
                    both_signs = (lrow.diff_hi<0 and rrow.diff_lo>0 if d>0
                                  else lrow.diff_lo>0 and rrow.diff_hi<0)
                    all_crossings.append(dict(state=state, axis=field, form=form, x=at,
                        y=np.interp(at, x[j:j+2], original.humidity.iloc[j:j+2]),
                        before='太阳辐射' if d>0 else '相对湿度', after='相对湿度' if d>0 else '太阳辐射',
                        hits=len(kept), lo=ci[0], hi=ci[1], earlier=same_direction[0], eight=same_direction[1],
                        twelve=same_direction[2], alt_model=same_direction[3], opposite_supported=both_signs,
                        stable=len(kept)>=80 and all(same_direction) and both_signs))
    hits = pd.DataFrame(all_crossings)
    hits.to_csv(EXPORT/'湿度与辐射同样本交点核验.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(all_curves).to_csv(EXPORT/'湿度与辐射同样本曲线.csv', index=False, encoding='utf-8-sig')
    print(hits.to_string(index=False))


if __name__ == '__main__':
    main()
