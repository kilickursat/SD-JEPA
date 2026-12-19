"""Tables and figures from sealed develop/test results (protocol section 7, stage `report`).

Everything is computed from the JSON summaries and per-query arrays written by earlier stages; no
model is re-run. Returns markdown, LaTeX and base64-encoded figures so the controller can store them
in the repository without downloading Volume files.
"""
import base64
import io
import json
from pathlib import Path

import numpy as np

from .common import THIN_RADII, load_npz, save_json

LABEL = {'prior': 'Depth prior', 'nearest': 'Nearest neighbour', 'idw': 'IDW indicators',
         'ik': 'Indicator kriging', 'gc': 'Layer correlation (GC)', 'jepa_dist': 'SD-JEPA',
         'sup_dist': 'Supervised control', 'jepa_nodist': 'SD-JEPA, no distance',
         'sup_nodist': 'Supervised, no distance'}
ORDER = ['prior', 'nearest', 'idw', 'ik', 'gc', 'sup_nodist', 'jepa_nodist', 'sup_dist', 'jepa_dist']


def _f(x, nd=3):
    return '–' if x is None or (isinstance(x, float) and not np.isfinite(x)) else f'{x:.{nd}f}'


def main_rows(res, key, sub='bracketed'):
    rows = []
    for m in ORDER:
        r = res.get(key, {}).get(m, {}).get(sub)
        if not r or not r.get('n_queries'):
            continue
        rock = r.get('rock') or {}
        iv = r.get('rock_interval') or {}
        rows.append(dict(method=m, brier=r['brier'], log=r['log'], acc=r['acc'], f1=r['macro_f1'],
                         f1g=r['macro_f1_groups'], ece=r['ece'], contact=r['contact_f1'],
                         rock_mae=rock.get('mae'), cover=iv.get('coverage'), width=iv.get('width'),
                         spt=r.get('spt_rmse'), n=r['n_queries'], p=r['n_projects']))
    return rows


HEAD = ['Method', 'Brier ↓', 'Log ↓', 'Acc ↑', 'F1 (9) ↑', 'F1 (groups) ↑', 'ECE ↓', 'Contact F1 ↑',
        'Rock MAE (m) ↓', 'Rock 90% cover', 'Rock width (m)', 'SPT RMSE ↓']


def markdown_table(rows):
    out = ['| ' + ' | '.join(HEAD) + ' |', '|' + '---|' * len(HEAD)]
    for r in rows:
        out.append('| ' + ' | '.join([LABEL[r['method']], _f(r['brier']), _f(r['log']), _f(r['acc']),
                                      _f(r['f1']), _f(r['f1g']), _f(r['ece']), _f(r['contact']),
                                      _f(r['rock_mae'], 2), _f(r['cover'], 2), _f(r['width'], 1),
                                      _f(r['spt'])]) + ' |')
    if rows:
        out.append(f"\n{rows[0]['n']} queries in {rows[0]['p']} projects.")
    return '\n'.join(out)


def latex_table(rows, caption, label):
    best = {k: min((r[k] for r in rows if r[k] is not None), default=None)
            for k in ('brier', 'log', 'ece', 'rock_mae', 'spt')}
    best.update({k: max((r[k] for r in rows if r[k] is not None), default=None)
                 for k in ('acc', 'f1', 'f1g', 'contact')})

    def cell(r, k, nd=3):
        s = _f(r[k], nd)
        return f'\\textbf{{{s}}}' if r[k] is not None and best.get(k) is not None and abs(r[k] - best[k]) < 1e-12 else s
    lines = ['\\begin{table*}[t]', '\\centering', '\\small', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
             '\\begin{tabular}{lrrrrrrrrrr}', '\\toprule',
             'Method & Brier$\\downarrow$ & Log$\\downarrow$ & Acc$\\uparrow$ & F1$_9\\uparrow$ & '
             'F1$_{\\mathrm{grp}}\\uparrow$ & ECE$\\downarrow$ & Contact F1$\\uparrow$ & Rock MAE$\\downarrow$ & '
             'Cover$_{90}$ & SPT RMSE$\\downarrow$ \\\\', '\\midrule']
    for r in rows:
        lines.append(' & '.join([LABEL[r['method']], cell(r, 'brier'), cell(r, 'log'), cell(r, 'acc'),
                                 cell(r, 'f1'), cell(r, 'f1g'), cell(r, 'ece'), cell(r, 'contact'),
                                 cell(r, 'rock_mae', 2), _f(r['cover'], 2), cell(r, 'spt')]) + ' \\\\')
        if r['method'] == 'gc':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}', '\\end{table*}']
    return '\n'.join(lines)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', bbox_inches='tight')
    return base64.b64encode(buf.getvalue()).decode()


def spacing_figure(res, prefix, title):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4), sharey=True)
    colors = {'prior': '#999999', 'nearest': '#8c6d31', 'idw': '#e6550d', 'ik': '#3182bd', 'gc': '#31a354',
              'sup_dist': '#756bb1', 'jepa_dist': '#d62728', 'sup_nodist': '#bcbddc', 'jepa_nodist': '#fc9272'}
    for ax, sub in zip(axes, ('bracketed', 'one_sided')):
        for m in ORDER:
            ys = [res.get(f'{prefix}_r{int(r)}', {}).get(m, {}).get(sub, {}).get('brier') for r in THIN_RADII]
            if all(y is None for y in ys):
                continue
            ax.plot(THIN_RADII, [np.nan if y is None else y for y in ys], marker='o', ms=3, lw=1.5,
                    color=colors[m], ls='--' if 'nodist' in m else '-', label=LABEL[m])
        ax.set_xlabel('Thinning radius r (m): visible holes closer than r removed')
        ax.set_title(f'{title}: {sub.replace("_", "-")} queries', fontsize=9)
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Project-mean Brier score (lower is better)')
    axes[1].legend(fontsize=7, frameon=False, loc='lower right')
    fig.tight_layout()
    out = _png(fig)
    plt.close(fig)
    return out


def skill_figure(conf, exploratory):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    items = [('H1', conf['H1']), ('H2', conf['H2'])]
    for k, v in sorted(exploratory.items()):
        if k.startswith('test_r0|') and k.endswith('|bracketed'):
            items.append((k.split('|')[1].replace('_vs_', ' vs ').replace('_', ' '), v))
    fig, ax = plt.subplots(figsize=(6, 0.45 * len(items) + 0.8))
    for i, (name, v) in enumerate(items):
        ax.errorbar(v['skill'], i, xerr=[[v['skill'] - v['lo']], [v['hi'] - v['skill']]], fmt='o',
                    color='#d62728' if name in ('H1', 'H2') else '#555555', capsize=3)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(range(len(items)), [n for n, _ in items], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel('Brier skill (1 − Brier_A / Brier_B); bars: bootstrap interval')
    ax.grid(axis='x', alpha=0.3)
    fig.tight_layout()
    out = _png(fig)
    plt.close(fig)
    return out


# ----------------------------------------------------------------------------- secondary tables
SPACING = ['0-25', '25-50', '50-100', '100-200', '>200']
DEVDIST = [('0', '50'), ('50', '200'), ('200', '1000'), ('1000', 'inf')]


def _b(res, key, m, sub, field='brier'):
    r = res.get(key, {}).get(m, {}).get(sub) or {}
    return r.get(field) if r.get('n_queries') else None


def _tex_tabular(caption, label, head, rows, align=None):
    align = align or 'l' + 'r' * (len(head) - 1)
    out = ['\\begin{table}[t]', '\\centering', '\\small', f'\\caption{{{caption}}}', f'\\label{{{label}}}',
           f'\\begin{{tabular}}{{{align}}}', '\\toprule', ' & '.join(head) + ' \\\\', '\\midrule']
    out += [' & '.join(r) + ' \\\\' for r in rows]
    out += ['\\bottomrule', '\\end{tabular}', '\\end{table}']
    return '\n'.join(out)


def _md_tabular(head, rows):
    return '\n'.join(['| ' + ' | '.join(head) + ' |', '|' + '---|' * len(head)] +
                     ['| ' + ' | '.join(r) + ' |' for r in rows])


def ablation_rows(res, prefix):
    rows = []
    for obj, (dist, nodist) in (('JEPA + supervised', ('jepa_dist', 'jepa_nodist')),
                                ('Supervised only', ('sup_dist', 'sup_nodist'))):
        row = [obj]
        for sub in ('bracketed', 'one_sided'):
            row += [_f(_b(res, f'{prefix}_r0', dist, sub)), _f(_b(res, f'{prefix}_r0', nodist, sub))]
        rows.append(row)
    return ['Objective', 'Brk: distance', 'Brk: no distance', '1-s: distance', '1-s: no distance'], rows


def radius_rows(res, prefix, sub='bracketed'):
    head = ['Method'] + [f'r={int(r)} m' for r in THIN_RADII]
    rows = []
    for m in ORDER:
        vals = [_b(res, f'{prefix}_r{int(r)}', m, sub) for r in THIN_RADII]
        if all(v is None for v in vals):
            continue
        rows.append([LABEL[m]] + [_f(v) for v in vals])
    n = [res.get(f'{prefix}_r{int(r)}', {}).get('prior', {}).get(sub, {}).get('n_queries') for r in THIN_RADII]
    return head, rows, n


def spacing_rows(res, key):
    """Brier by realised nearest-context distance (all supports pooled)."""
    present = [b for b in SPACING if any(_b(res, key, m, 'spacing_' + b) is not None for m in ORDER)]
    head = ['Method'] + [f'{b} m' for b in present]
    rows = [[LABEL[m]] + [_f(_b(res, key, m, 'spacing_' + b)) for b in present]
            for m in ORDER if any(_b(res, key, m, 'spacing_' + b) is not None for b in present)]
    counts = ['Queries (projects)'] + [
        f"{res[key]['prior']['spacing_' + b]['n_queries']} ({res[key]['prior']['spacing_' + b]['n_projects']})"
        for b in present]
    return head, rows + [counts]


def devdist_rows(res, key):
    subs = [f'devdist_{lo}_{hi}' for lo, hi in DEVDIST]
    labels = ['$\\le$50 m' if lo == '0' else (f'>{lo} m' if hi == 'inf' else f'{lo}--{hi} m') for lo, hi in DEVDIST]
    head = ['Method'] + labels
    rows = [[LABEL[m]] + [_f(_b(res, key, m, s)) for s in subs] for m in ORDER
            if any(_b(res, key, m, s) is not None for s in subs)]
    rows.append(['Queries (projects)'] + [
        f"{res[key]['prior'][s]['n_queries']} ({res[key]['prior'][s].get('n_projects', 0)})" for s in subs])
    return head, rows


def seed_rows(res, keys):
    name = lambda k: {'val_r0': 'Val', 'devtest_r0': 'Dev-test', 'test_r0': 'Test'}.get(k, k)
    head = ['Variant'] + [f'{name(k)} seed {s}' for k in keys for s in range(3)] + \
        [f'{name(k)} ensemble' for k in keys]
    rows = []
    for v in ('jepa_dist', 'sup_dist', 'jepa_nodist', 'sup_nodist'):
        row = [LABEL[v]]
        row += [_f(_b(res, k, f'{v}#s{s}', 'bracketed'), 4) for k in keys for s in range(3)]
        row += [_f(_b(res, k, v, 'bracketed'), 4) for k in keys]
        rows.append(row)
    return head, rows


def exploratory_rows(expl):
    rows = []
    for k in sorted(expl):
        key, pair, sub = k.split('|')
        a, b = pair.split('_vs_')
        e = expl[k]
        rows.append([key.replace('test_', ''), LABEL.get(a, a), LABEL.get(b, b), sub.replace('_', '-'),
                     f"{e['skill']:+.4f}", f"[{e['lo']:+.4f}, {e['hi']:+.4f}]",
                     f"{e['better_projects']}/{e['worse_projects']}", str(e['projects'])])
    return ['Radius', 'A', 'B', 'Support', 'Skill of A', '95% CI', 'Projects A better/worse', 'Projects'], rows


def secondary(res, prefix, tag, title):
    """Markdown and LaTeX for the secondary tables of one evaluation set."""
    md, tex = [], {}
    h, r = ablation_rows(res, prefix)
    md += [f'### {title}: 2x2 ablation (Brier, r = 0)', _md_tabular(h, r), '']
    tex[f'{tag}_ablation.tex'] = _tex_tabular(
        f'{title}: distance conditioning $\\times$ objective (project-mean Brier, $r=0$; Brk bracketed, 1-s one-sided).',
        f'tab:{tag}_abl', h, r)
    h, r, n = radius_rows(res, prefix)
    md += [f'### {title}: Brier by thinning radius (bracketed)', _md_tabular(h, r),
           'Queries per radius: ' + ', '.join(str(x) for x in n), '']
    tex[f'{tag}_radius.tex'] = _tex_tabular(
        f'{title}: project-mean Brier of bracketed queries after removing visible holes within $r$.',
        f'tab:{tag}_radius', h, r)
    h, r = spacing_rows(res, f'{prefix}_r0')
    md += [f'### {title}: Brier by realised nearest-context distance (r = 0, all queries)', _md_tabular(h, r), '']
    tex[f'{tag}_spacing.tex'] = _tex_tabular(
        f'{title}: project-mean Brier by distance from the query to its nearest context hole ($r=0$, all queries).',
        f'tab:{tag}_spacing', h, r)
    return md, tex


def stage_report(root, cfg, out):
    root, out = Path(root), Path(out)
    dev = json.loads((root / 'develop' / 'results.json').read_text())
    sel = json.loads((root / 'develop' / 'selection.json').read_text())
    files, md = {}, ['# SD-JEPA v2 results', '']
    md += ['## Development (validation split, bracketed, r = 0)', markdown_table(main_rows(dev['results'], 'val_r0')), '']
    md += ['## Development test (exploratory, bracketed, r = 0)',
           markdown_table(main_rows(dev['results'], 'devtest_r0')), '']
    md += ['## Selections', '```json', json.dumps(sel, indent=1)[:4000], '```', '']
    tex = {'dev_val.tex': latex_table(main_rows(dev['results'], 'val_r0'),
                                      'Validation split, bracketed queries, no thinning.', 'tab:val'),
           'dev_devtest.tex': latex_table(main_rows(dev['results'], 'devtest_r0'),
                                          'Development-test split (exploratory), bracketed queries, no thinning.',
                                          'tab:devtest')}
    for prefix, tag, title in (('val', 'val', 'Validation'), ('devtest', 'devtest', 'Development test')):
        m2, t2 = secondary(dev['results'], prefix, tag, title)
        md += m2
        tex.update(t2)
    h, r = seed_rows(dev['results'], ['val_r0', 'devtest_r0'])
    md += ['### Seeds (bracketed Brier, r = 0)', _md_tabular(h, r), '']
    files['spacing_val.pdf'] = spacing_figure(dev['results'], 'val', 'Validation')
    files['spacing_devtest.pdf'] = spacing_figure(dev['results'], 'devtest', 'Development test')
    test_path = root / 'test' / 'results.json'
    if test_path.exists():
        t = json.loads(test_path.read_text())
        conf = t['confirmatory']
        md += ['## Confirmatory test (fresh pool, bracketed, r = 0)',
               markdown_table(main_rows(t['results'], 'test_r0')), '',
               f"H1 (SD-JEPA vs {t['comparator']}): skill {conf['H1']['skill']:.4f}, "
               f"97.5% CI [{conf['H1']['lo']:.4f}, {conf['H1']['hi']:.4f}], supported={conf['H1']['supported']}",
               f"H2 (SD-JEPA vs supervised control): skill {conf['H2']['skill']:.4f}, "
               f"97.5% CI [{conf['H2']['lo']:.4f}, {conf['H2']['hi']:.4f}], supported={conf['H2']['supported']}", '']
        md += ['## Test, one-sided queries (exploratory)', markdown_table(main_rows(t['results'], 'test_r0', 'one_sided')), '']
        tex['test.tex'] = latex_table(main_rows(t['results'], 'test_r0'),
                                      'Fresh test pool, bracketed queries, no thinning (confirmatory endpoint: Brier).',
                                      'tab:test')
        tex['test_onesided.tex'] = latex_table(main_rows(t['results'], 'test_r0', 'one_sided'),
                                               'Fresh test pool, one-sided queries (exploratory).', 'tab:test1')
        m2, t2 = secondary(t['results'], 'test', 'test', 'Test')
        md += m2
        tex.update(t2)
        h, r = devdist_rows(t['results'], 'test_r0')
        md += ['### Test: Brier by distance from the query to the nearest development site (bracketed, r = 0)',
               _md_tabular(h, r), '']
        tex['test_devdist.tex'] = _tex_tabular(
            'Test: project-mean Brier of bracketed queries by distance to the nearest development site ($r=0$).',
            'tab:test_devdist', h, r)
        h, r = seed_rows(t['results'], ['test_r0'])
        md += ['### Test seeds (bracketed Brier, r = 0)', _md_tabular(h, r), '']
        tex['test_seeds.tex'] = _tex_tabular('Test: bracketed Brier of each seed and of the three-seed ensemble ($r=0$).',
                                             'tab:test_seeds', h, r)
        h, r = exploratory_rows(t['exploratory'])
        md += ['### Test: exploratory paired comparisons (95% unadjusted)', _md_tabular(h, r), '']
        tex['test_exploratory.tex'] = _tex_tabular(
            'Test: exploratory paired project-bootstrap comparisons (Brier skill of A over B, 95\\% unadjusted).',
            'tab:test_expl', h, r, 'llllrrrr')
        ss = {h_: conf[h_].get('seed_sensitivity') for h_ in ('H1', 'H2')}
        md += ['Seed sensitivity: ' + json.dumps(ss), '']
        files['spacing_test.pdf'] = spacing_figure(t['results'], 'test', 'Test')
        files['skill_test.pdf'] = skill_figure(conf, t['exploratory'])
        save_json(out / 'test_summary.json', dict(confirmatory=conf, comparator=t['comparator'],
                                                  test_pool=t.get('test_pool')))
    text = '\n'.join(md)
    (out / 'RESULTS.md').write_text(text)
    for k, v in tex.items():
        (out / k).write_text(v)
    for k, v in files.items():
        (out / k).write_bytes(base64.b64decode(v))
    return dict(markdown=text, tex=tex, figures=files)
