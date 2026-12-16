"""Typeset stored server93 estimates. No numerical experiments or source data reads."""
import csv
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
    saved=read('calibration',('base','rule'))
    assert len(saved)==35
    groups=[]
    for base in ('tree','DLinear','PatchTST','DualTimesField','blend_DLinear',
                 'blend_DualTimesField','blend_PatchTST'):
        name=TREE if base=='tree' else (r'\bi{Blend}{融合} ('+base[6:]+')' if base.startswith('blend_')
                                        else r'\bi{Anchored '+base+'}{锚定 '+base+'}')
        rows=[]
        for method in ('raw','LS-CQR','Sym-ACI','LS-ACI'):
            d=saved[base,method]
            def f(key,n=1):
                return format(float(d[key]),f'.{n}f')
            rows.append([name if not rows else '',method if rows else '--',
                         f('qs',2)+r' $\pm$ '+f('qs_sd_sample',2),f('mae',2),
                         f('cov80_pct')+r'\% / '+f('cov90_pct')+r'\%',f('width80')+' / '+f('width90')])
        groups.append(rows)
    inject('cold',r'\bi{Calibration from January 2023 without previous errors. QS includes the sample '
           r'standard deviation across three seeds.}{从 2023 年 1 月开始校准，不使用此前的误差。QS 同时报告三个种子间的样本标准差。}',groups)


if __name__=='__main__':
    battery()
    if (RESULTS / 'calibration/calibration_audit.json').is_file():
        cold()
    else:
        print('Keeping the existing calibration table until the replay has been verified.')
