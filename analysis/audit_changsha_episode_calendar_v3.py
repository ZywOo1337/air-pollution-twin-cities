"""Describe festival phases of the 420 frozen case/control windows; no fits."""
from pathlib import Path
import datetime
import hashlib
import json

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / 'outputs/changsha_optimization_20261112'
OUT = BASE / '诊断'
WINDOWS = ROOT / 'outputs/changsha_stage2_stage3_20261111/第三步模型诊断/全部过程及对照_窗口主表.csv'
CALENDAR = BASE / '春节日期_2015至2025_官方核对.csv'
PHASES = ['CNY_eve', 'CNY_day0', 'CNY_week0_6', 'lantern',
          'CNY_eve_pm1', 'CNY_day0_pm1', 'CNY_week0_6_pm1', 'lantern_pm1']


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(frame, name):
    frame.to_csv(OUT / name, index=False, encoding='utf-8-sig', float_format='%.12g')


def main():
    windows = pd.read_csv(WINDOWS)
    assert len(windows) == 420 and windows.window_id.is_unique
    assert windows.window_role.value_counts().to_dict() == {'control': 270, 'case': 150}
    assert windows.event_id.nunique() == 150
    calendar = pd.read_csv(CALENDAR, parse_dates=['CNY_date', 'CNY_eve', 'lantern_date'])
    assert calendar.calendar_year.is_unique
    assert ((calendar.CNY_date - calendar.CNY_eve).dt.days == 1).all()
    assert ((calendar.lantern_date - calendar.CNY_date).dt.days == 14).all()
    table = calendar.set_index('calendar_year')
    records = []
    for window in windows.to_dict('records'):
        for date in pd.date_range(window['window_start'], window['window_end']):
            holiday = table.loc[date.year]
            cny = int((date - holiday.CNY_date).days)
            lantern = int((date - holiday.lantern_date).days)
            records.append({**window, 'Date': date, 'calendar_year': date.year,
                'CNY_date': holiday.CNY_date, 'lantern_date': holiday.lantern_date,
                'CNY_relative_day_unclipped': cny,
                'v3_CNY_relative_day': cny if -21 <= cny <= 21 else 32,
                'lantern_relative_day': lantern,
                'CNY_eve': cny == -1, 'CNY_day0': cny == 0,
                'CNY_week0_6': 0 <= cny <= 6, 'lantern': lantern == 0,
                'CNY_eve_pm1': -2 <= cny <= 0,
                'CNY_day0_pm1': -1 <= cny <= 1,
                'CNY_week0_6_pm1': -1 <= cny <= 7,
                'lantern_pm1': -1 <= lantern <= 1})
    daily = pd.DataFrame(records)
    summaries = []
    for window in windows.to_dict('records'):
        part = daily[daily.window_id.eq(window['window_id'])]
        row = {**window, 'window_days': len(part),
               'CNY_relative_day_min': int(part.CNY_relative_day_unclipped.min()),
               'CNY_relative_day_max': int(part.CNY_relative_day_unclipped.max()),
               'v3_CNY_relative_day_values': '|'.join(map(str, sorted(part.v3_CNY_relative_day.unique()))),
               'lantern_relative_day_min': int(part.lantern_relative_day.min()),
               'lantern_relative_day_max': int(part.lantern_relative_day.max())}
        for phase in PHASES:
            row[phase + '_days'] = int(part[phase].sum())
            row[phase + '_fraction'] = float(part[phase].mean())
            row[phase + '_dates'] = '|'.join(part.loc[part[phase], 'Date'].dt.strftime('%Y-%m-%d'))
        summaries.append(row)
    summary = pd.DataFrame(summaries)
    cases = summary[summary.window_role.eq('case')].set_index('event_id')
    pairs = []
    for control in summary[summary.window_role.eq('control')].to_dict('records'):
        case = cases.loc[control['event_id']]
        row = {k: control[k] for k in ['event_id', 'category', 'selection_status', 'window_id',
                                       'match_rank', 'window_start', 'window_end', 'matching_distance']}
        row.update(case_start=case.window_start, case_end=case.window_end)
        for phase in PHASES:
            ncase, ncontrol = int(case[phase + '_days']), int(control[phase + '_days'])
            row[phase + '_case_days'], row[phase + '_control_days'] = ncase, ncontrol
            row[phase + '_overlap_status_differs'] = (ncase > 0) != (ncontrol > 0)
            row[phase + '_case_minus_control_fraction'] = case[phase + '_fraction'] - control[phase + '_fraction']
        pairs.append(row)
    pairs = pd.DataFrame(pairs)
    count_rows = []
    for role, part in summary.groupby('window_role', sort=False):
        for phase in PHASES:
            count_rows.append({'window_role': role, 'phase': phase, 'total_windows': len(part),
                'overlapping_windows': int(part[phase + '_days'].gt(0).sum()),
                'covered_window_days': int(part[phase + '_days'].sum()),
                'total_window_days': int(part.window_days.sum())})
    counts = pd.DataFrame(count_rows)
    exports = {'原420窗口_春节元宵逐日覆盖.csv': daily,
               '原150过程与270对照_春节元宵覆盖.csv': summary,
               '原270匹配对照_春节元宵相位差异.csv': pairs,
               '原420窗口_春节元宵覆盖汇总.csv': counts}
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in exports.items():
        write(frame, name)
    focus = summary[summary.event_id.eq('HUM-20230205')]
    assert len(focus) == 3
    assert focus.loc[focus.window_role.eq('case'), 'lantern_days'].item() == 1
    assert focus.loc[focus.window_role.eq('case'), 'lantern_pm1_days'].item() == 2
    assert focus.loc[focus.window_role.eq('control'), ['lantern_days', 'lantern_pm1_days']].to_numpy().sum() == 0
    lines = ['# 原150过程及270对照的春节与元宵相位核查', '',
        '按已冻结窗口主表逐日连接本轮已核官方日历。保留全部150个case和270个已有control；没有重选候选、改变匹配、拟合模型或推断排放。', '',
        '覆盖均为自然日窗口覆盖；不同窗口共享同一天时分别计数，不代表独立日期数或站点样本数。CNY_eve=除夕，CNY_day0=正月初一，CNY_week0_6=初一至初七；lantern=正月十五。pm1表示相位区间向前后各扩1日：除夕[-2,0]、初一[-1,1]、首周[-1,7]及元宵[-1,1]。', '',
        '|窗口角色|相位|覆盖窗口数/总数|覆盖窗口日数|',
        '|---|---|---:|---:|']
    for row in count_rows:
        lines.append(f"|{row['window_role']}|{row['phase']}|{row['overlapping_windows']}/{row['total_windows']}|{row['covered_window_days']}|")
    lines += ['', '## 固定推荐HUM-20230205', '',
        '原核心2023-02-05至07日正好从元宵日开始：春节相对日14至16，元宵相对日0至2。核心3天中元宵当天1天、元宵±1日2天。', '',
        'control1为2023-02-10至12日，春节相对日19至21、元宵后5至7天；control2为2022-12-06至08日，既不在春节首周，也不覆盖元宵或元宵±1日。两个control与核心的节庆相位不相同。因此该天气匹配不充分控制节庆活动、排放或输送变化，不能将case/control污染差异全部解释为湿度作用。', '',
        '主49列的cny_relative_day保留春节前后21天，已将元宵对应的14至16编码为连续相位，但没有独立元宵哑变量。既定45列消融删除全部春节4列，不能把结果单独归因于元宵，更不能识别烟花排放因果效应。尚无本核查提供的烟花排放观测。', '',
        '此诊断补充原推荐个例的解释限制；不撤换任何原推荐过程，也不重新匹配对照。完整新OOF齐后可在固定键上追加该例和两个对照的双目标模型误差，以检验节庆控制后的剩余误差。', '',
        '## 复核文件', '',
        f'- 冻结窗口源：{WINDOWS}',
        f'- 官方日期核对表：{CALENDAR}；表内保留各年官方来源链接。',
        '- 逐日表、420窗口汇总、270对照配对相位差及按角色覆盖汇总均在本目录。']
    note = OUT / '原150过程与270对照_春节元宵相位核查.md'
    note.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    meta = {'timestamp': datetime.datetime.now().isoformat(), 'status': 'complete_calendar_diagnostic',
        'case_windows': 150, 'control_windows': 270, 'window_day_records': len(daily),
        'window_source': str(WINDOWS), 'window_source_sha256': sha(WINDOWS),
        'official_calendar_sha256': sha(CALENDAR), 'script_sha256': sha(__file__),
        'candidate_or_match_changes': 0, 'model_fits': 0, 'causal_firework_effect_estimated': False,
        'output_sha256': {name: sha(OUT / name) for name in exports},
        'note_sha256': sha(note)}
    (OUT / '原420窗口_春节元宵核查元数据.json').write_text(
        json.dumps(meta, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'case': 150, 'control': 270, 'window_days': len(daily),
                      'coverage': count_rows}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
