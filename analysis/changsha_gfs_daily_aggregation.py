"""Daily features from one exact NOAA GFS initialization."""
from datetime import datetime, time, timedelta, timezone

import numpy as np
import pandas as pd


CHINA = timezone(timedelta(hours=8))
LEADS = tuple(range(12,34,3))
GFS_VARIABLES = ['temperature_2m', 'relative_humidity_2m', 'wind_u_10m', 'wind_v_10m',
                 'downward_short_wave_radiation_flux_surface', 'precipitation_surface']
GFS_POINT = {'latitude': 28.25, 'longitude': 113.}


def gfs_cycle(target_day):
    return datetime.combine(target_day-timedelta(days=1),time(6),tzinfo=timezone.utc)


def as_utc(value):
    return value.astimezone(timezone.utc).isoformat().replace('+00:00','Z')


def summarize_day(day,init,leads,data):
    instant = np.isin(leads,LEADS)
    t,rh,u,v,rad,rain = (data[key] for key in GFS_VARIABLES)
    assert ((rh>=0)&(rh<=100.05)).all()
    assert (rain>=0).all()
    daily = dict(Date=day.isoformat(),init_utc=as_utc(init),forecasts_3h=int(instant.sum()),
                 gfs_t2m_mean_c=float(t[instant].mean()),gfs_t2m_max_c=float(t[instant].max()),
                 gfs_rh_mean_pct=float(rh[instant].mean()),gfs_rh_min_pct=float(rh[instant].min()),
                 gfs_u_mean_ms=float(u[instant].mean()),gfs_v_mean_ms=float(v[instant].mean()),
                 gfs_ws_vector_ms=float(np.hypot(u[instant].mean(),v[instant].mean())),
                 gfs_solar_08_20_mj_m2=float(rad[np.isin(leads,[24,30])].sum()*6*3600e-6),
                 gfs_precip_mm=float(rain[(leads>=11)&(leads<=34)].sum()*3600))
    table = pd.DataFrame(dict(Date=day.isoformat(),init_utc=as_utc(init),lead_h=leads,
                              valid_beijing=[(init+timedelta(hours=int(h))).astimezone(CHINA).isoformat() for h in leads],
                              **data))
    return daily, table
