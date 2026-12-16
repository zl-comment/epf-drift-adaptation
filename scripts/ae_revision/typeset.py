"""Typeset stored server93 estimates. No numerical experiments or source data reads."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TEX = ROOT / 'paper/applied_energy_v2/tables'
RESULTS = ROOT / 'docs/research/ae_v2_server93'
TREE = r'\bi{Rolling tree}{滚动树}'


def read(folder, field):
    with (RESULTS / folder / (folder+'_summary.csv')).open() as f:
        rows=list(csv.DictReader(f))
    indexed={tuple(row[k] for k in field):row for row in rows}
    assert len(indexed)==len(rows)
    return indexed


def inject(name,caption,groups):
    path=TEX/(name+'.tex')
    lines=path.read_text().splitlines()
    assert lines[1].endswith(r'\label{tab:'+name+'}')
    lines[1]=r'\captionof{table}{'+caption+r'}\label{tab:'+name+'}'
    assert lines[4]==r'\midrule' and lines[-2].startswith(r'\bottomrule')
    material=lines[:4]
    for group in groups:
        material.append(r'\midrule')
        material.extend(' & '.join(row)+r' \\' for row in group)
    path.write_text('\n'.join(material+lines[-2:])+'\n')


def money(x,sign=False):
    return format(float(x),'+,.1f' if sign else ',.1f').replace(',','{,}')


def battery():
    saved=read('storage',('scenario',))
    assert len(saved)==15
    groups=[]
    for model,label in [(0,r'\bi{Perfect foresight}{完全预知电价}'),(10,'DualTimesField'),
                        (11,r'\bi{Anchored DLinear}{锚定 DLinear}'),(24,TREE),(25,TREE),
                        (27,r'\bi{Blend}{融合} (DLinear)'),(28,r'\bi{Blend}{融合} (DualTimesField)'),
                        (29,r'\bi{Blend}{融合} (PatchTST)')]:
        rows=[]
        for risk in (['0','0.25'] if model else ['--']):
            r=saved[(f'{model}@{risk}' if model else 'oracle',)]
            rows.append([*(['','',''] if rows else [str(model or '--'),label,'LS-ACI' if model>=25 else '--']),
                         risk,money(r['annual_kAUD']),money(r['capture_pct'])+r'\%',
                         '$'+money(r['tail_AUD'],True)+'$',money(r['loss_days_pct'])+r'\%'])
        groups.append(rows)
    inject('battery',r'\bi{Battery dispatch over 731 days. Annualised net revenue is in thousands of AUD. '
           r'Capture is the share of perfect-foresight revenue. The tail mean is daily net revenue '
           r'averaged over the 37 worst days (AUD).}{731 天的储能调度模拟。年化净收益以千澳元计。捕获率为年化净收益'
           r'占完全预知电价时收益的比例。尾部均值为收益最低的 37 天的平均日净收益（澳元）。}',groups)


def cold():
    """Typeset the complete cold-start comparison separately from the main test."""
    audit = json.loads((RESULTS / 'calibration/calibration_audit.json').read_text())
    if audit['table_D_cells'] != 140 or audit['mismatches'] or audit['origins'] != 17521:
        raise ValueError('The archived calibration scores did not pass the replay audit')
    saved = read('calibration', ('base', 'rule'))
    bases = ('tree', 'DLinear', 'PatchTST', 'DualTimesField', 'blend_DLinear',
             'blend_DualTimesField', 'blend_PatchTST')
    rules = {'raw': r'\bi{Raw}{未校准}', 'location_floor': r'$\kappa=1$',
             'LS-CQR': 'LS-CQR', 'Sym-ACI': 'Sym-ACI', 'LS-ACI': 'LS-ACI'}
    assert set(saved) == {(b, k) for b in bases for k in rules}
    with (RESULTS / 'calibration/calibration_paired.csv').open() as f:
        pairs = [r for r in csv.DictReader(f) if r['metric'] == 'qs'
                 and r['candidate'] == 'LS-ACI' and r['reference'] == 'Sym-ACI']
    by_block = {(r['base'], int(r['block_days'])): r for r in pairs}
    assert len(pairs) == len(by_block) == 2 * len(bases)
    lines = [
        r'\par\smallskip\noindent\begin{minipage}{\linewidth}\centering\footnotesize\setlength{\tabcolsep}{2pt}',
        r'\captionof{table}{\bi{Calibration without prior errors, 2023--2024. '
        r'$\Delta$QS is the difference in unrounded scores (LS-ACI minus Sym-ACI). '
        r'Pointwise 95\% intervals use seven-day blocks.}'
        r'{2023--2024 年无初始误差记录的校准对照。$\Delta$QS 按未舍入的分位评分计算（LS-ACI 减 Sym-ACI）。'
        r'逐项 95\% 区间采用七日分块。}}\label{tab:cold}',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrr@{}}\toprule',
        r'\multicolumn{7}{@{}l}{\itshape \bi{A. Quantile scores (AUD/MWh)}{A. 分位评分（AUD/MWh）}}\\',
        ' & '.join([r'\bi{Forecast}{预测方法}', *rules.values(), r'$\Delta$QS [95\%]']) + r' \\',
        r'\midrule',
    ]
    for base in bases:
        if base == 'tree':
            label = TREE
        elif base.startswith('blend_'):
            label = r'\bi{Blend}{融合} (' + base[6:] + ')'
        else:
            label = r'\bi{Anchored ' + base + '}{锚定 ' + base + '}'
        scores = {k: float(saved[base, k]['qs']) for k in rules}
        for days in (7, 14):
            row = by_block[base, days]
            assert abs(scores['LS-ACI'] - scores['Sym-ACI'] - float(row['estimate'])) < 1e-10
            assert float(row['low95']) <= float(row['high95'])
        pair = by_block[base, 7]
        delta, low, high = (float(pair[key]) for key in ('estimate', 'low95', 'high95'))
        diff = '$' + rf'{delta:+.3f}\,[{low:.3f},{high:.3f}]$'
        lines.append(' & '.join([label, *(f'{v:.3f}' for v in scores.values()), diff]) + r' \\')
    lines.extend([
        r'\midrule\end{tabular*}\par',
        r'\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}lrrrrrrr@{}}',
        r'\multicolumn{8}{@{}l}{\itshape \bi{B. Rolling tree}{B. 滚动树}}\\',
        r' & & \multicolumn{3}{c}{80\%} & \multicolumn{3}{c}{90\%}\\',
        r'\cmidrule(lr){3-5}\cmidrule(lr){6-8}',
        r'\bi{Calibration}{校准} & MAE & $C_{80}$ & $W_{80}$ & \bi{Below / above}{低于下限 / 高于上限} & '
        r'$C_{90}$ & $W_{90}$ & \bi{Below / above}{低于下限 / 高于上限} \\',
        r'\midrule',
    ])
    for rule, label in rules.items():
        row = saved['tree', rule]
        values = [label, format(float(row['mae']), '.2f')]
        for level in (80, 90):
            cov = float(row[f'cov{level}_pct'])
            width = float(row[f'width{level}'])
            below = float(row[f'miss_low{level}_pct'])
            above = float(row[f'miss_high{level}_pct'])
            assert abs(cov + below + above - 100) < 1e-8
            values.extend([f'{cov:.2f}', f'{width:.1f}', f'{below:.2f} / {above:.2f}'])
        lines.append(' & '.join(values) + r' \\')
    lines.extend([
        r'\bottomrule\end{tabular*}',
        r'\par\smallskip\raggedright{}\bi{MAE and mean width ($W$) are in AUD/MWh. '
        r'Coverage ($C$) and the fractions of prices below and above each interval are percentages.}'
        r'{MAE 和平均区间宽度（$W$）的单位为 AUD/MWh。覆盖率（$C$）以及电价低于下限和高于上限的比例均以百分数表示。}',
        r'\end{minipage}\par\smallskip',
    ])
    (TEX / 'cold.tex').write_text('\n'.join(lines) + '\n')


if __name__=='__main__':
    battery()
    if (RESULTS / 'calibration/calibration_audit.json').is_file():
        cold()
    else:
        print('Keeping the existing calibration table until the replay has been verified.')
