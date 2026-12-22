"""Compare held-out predictions with and without ozone across the four Changsha contexts."""
from changsha_o3_background import BASE, KEYS, OUT, boot_means, interval
from changsha_paired_rh_solar import block_draws
from model_changsha_pm25_ozone import OUT as POOLED, np, pd, write_csv


def main():
    prediction = pd.read_csv(POOLED/'测试集逐站逐日预测.csv', parse_dates=['Date'])
    labels = pd.read_csv(BASE/'四情景_逐站点日分组.csv', parse_dates=['Date'])
    held = labels[labels.period.eq('留出期')].reset_index(drop=True)
    pd.testing.assert_frame_equal(prediction[KEYS+['CPM']], held[KEYS+['CPM']], check_dtype=False)
    rows = []
    for period in ['holdout', '2023', '2024']:
        selected = np.ones(len(held), bool) if period=='holdout' else held.custom_year.eq(int(period)).to_numpy()
        frame = held.loc[selected].reset_index(drop=True)
        forecasts = prediction.loc[selected].reset_index(drop=True)
        location, draws = block_draws(frame)
        for covariates, baseline, with_ozone in [
            ('weather', 'pred_weather','pred_weather_o3'),
            ('with_gases', 'pred_gases','pred_gases_o3'),
        ]:
            residual = forecasts[[baseline,with_ozone]].to_numpy() - frame.CPM.to_numpy()[:, None]
            for context in range(5):
                sample = frame.state.eq(context).to_numpy() if context else np.ones(len(frame), bool)
                for key, error, transform in [('MAE', np.abs(residual), np.asarray),
                                              ('RMSE', np.square(residual), np.sqrt)]:
                    comparison = transform(error[sample].mean(axis=0))
                    result = transform(boot_means(error, sample, location, draws))
                    lo, hi, _ = interval(result[:,0]-result[:,1], 1900)
                    rows.append(dict(period=period,state=context,model=covariates,metric=key,
                                     n=int(sample.sum()),dates=frame.Date[sample].nunique(),
                                     without_O3=comparison[0],with_O3=comparison[1],
                                     gain=comparison[0]-comparison[1],lo95=lo,hi95=hi))
    result = pd.DataFrame(rows)
    write_csv(result,OUT/'加入O3_四情景留出期误差变化.csv')
    print(result[(result.period=='holdout')&(result.metric=='RMSE')].round(3).to_string(index=False))


if __name__=='__main__':
    main()
