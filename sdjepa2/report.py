"""Tables and figures from sealed develop/test results (protocol section 7, stage `report`).

Everything is computed from the JSON summaries and per-query arrays written by earlier stages; no
model is re-run. Returns markdown, LaTeX and base64-encoded figures so the controller can store them
in the repository without downloading Volume files.
"""
import base64
import io
import json
import re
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
                         spt=r.get('spt_rmse'), n=r['n_queries'], p=r['n_projects'], rock_n=rock.get('n'),
                         spt_n=r.get('spt_n')))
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
        out.append(f"\n{rows[0]['n']} queries in {rows[0]['p']} projects; depth to rock scored on "
                   f"{rows[0]['rock_n']} queries with a known capped value; SPT on {rows[0]['spt_n']} exact tests.")
    return '\n'.join(out)


def latex_table(rows, caption, label):
    best = {k: min((r[k] for r in rows if r[k] is not None), default=None)
            for k in ('brier', 'log', 'ece', 'rock_mae', 'spt')}
    best.update({k: max((r[k] for r in rows if r[k] is not None), default=None)
                 for k in ('acc', 'f1', 'f1g', 'contact')})

    def cell(r, k, nd=3):
        s = _f(r[k], nd)
        return f'\\textbf{{{s}}}' if r[k] is not None and best.get(k) is not None and abs(r[k] - best[k]) < 1e-12 else s
    lines = ['\\begin{table*}[t]', '\\centering', '\\small', f'\\caption{{{caption} Bold: best value per column.}}',
             f'\\label{{{label}}}',
             '\\resizebox{\\textwidth}{!}{%', '\\begin{tabular}{lrrrrrrrrrrr}', '\\toprule',
             'Method & Brier$\\downarrow$ & Log$\\downarrow$ & Acc$\\uparrow$ & F1$_9\\uparrow$ & '
             'F1$_{\\mathrm{grp}}\\uparrow$ & ECE$\\downarrow$ & Contact F1$\\uparrow$ & Rock MAE$\\downarrow$ & '
             'Cover$_{90}$ & Width$_{90}$ (m) & SPT RMSE$\\downarrow$ \\\\', '\\midrule']
    for r in rows:
        lines.append(' & '.join([LABEL[r['method']], cell(r, 'brier'), cell(r, 'log'), cell(r, 'acc'),
                                 cell(r, 'f1'), cell(r, 'f1g'), cell(r, 'ece'), cell(r, 'contact'),
                                 cell(r, 'rock_mae', 2), _f(r['cover'], 2), _f(r['width'], 1),
                                 cell(r, 'spt')]) + ' \\\\')
        if r['method'] == 'gc':
            lines.append('\\midrule')
    lines += ['\\bottomrule', '\\end{tabular}}', '\\end{table*}']
    return '\n'.join(lines)


def _png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='pdf', bbox_inches='tight')
    return base64.b64encode(buf.getvalue()).decode()


STYLE = {'prior': ('#999999', '-', 'o'), 'nearest': ('#8c6d31', '-', 'o'), 'idw': ('#e6550d', '-', 'o'),
         'ik': ('#3182bd', '-', 'o'), 'gc': ('#31a354', '-', 'o'), 'sup_nodist': ('#756bb1', '--', 's'),
         'jepa_nodist': ('#d62728', '--', '^'), 'sup_dist': ('#756bb1', ':', 's'), 'jepa_dist': ('#d62728', '-', '^')}


def _mpl():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 8, 'legend.fontsize': 7,
                         'pdf.fonttype': 42})
    return plt


def spacing_figure(res, prefix, title):
    plt = _mpl()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for ax, sub in zip(axes, ('bracketed', 'one_sided')):
        for m in ORDER:
            ys = [res.get(f'{prefix}_r{int(r)}', {}).get(m, {}).get(sub, {}).get('brier') for r in THIN_RADII]
            if all(y is None for y in ys):
                continue
            col, ls, mk = STYLE[m]
            ax.plot(THIN_RADII, [np.nan if y is None else y for y in ys], marker=mk, ms=3.5, lw=1.4,
                    color=col, ls=ls, label=LABEL[m], mfc='white' if 'sup' in m else col)
        ax.set_xlabel('Thinning radius $r$ (m)')
        ax.set_xticks(THIN_RADII)
        ax.set_title(f'{title}: {sub.replace("_", "-")} queries')
        ax.grid(alpha=0.3)
    axes[0].set_ylabel('Project-mean Brier score (lower is better)')
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc='lower center', ncol=5, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    out = _png(fig)
    plt.close(fig)
    return out


def skill_figure(conf, exploratory, comparator):
    """Left: confirmatory and exploratory skills at r = 0. Right: skill over the comparator by radius."""
    plt = _mpl()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.1), gridspec_kw=dict(width_ratios=[1.25, 1]))
    rows = [('H1: SD-JEPA vs ' + LABEL[comparator], conf['H1'], None, '#d62728'),
            ('H2: SD-JEPA vs supervised control', conf['H2'], None, '#d62728')]
    pairs = [('sup_dist', comparator), ('jepa_dist', 'jepa_nodist'), ('sup_dist', 'sup_nodist')]
    for a, b in pairs:
        rows.append((f'{LABEL[a]} vs {LABEL[b]}', exploratory.get(f'test_r0|{a}_vs_{b}|bracketed'),
                     exploratory.get(f'test_r0|{a}_vs_{b}|one_sided'), '#444444'))
    for i, (name, v, v1, col) in enumerate(rows):
        if v:
            ax.errorbar(v['skill'], i - 0.12, xerr=[[v['skill'] - v['lo']], [v['hi'] - v['skill']]], fmt='o',
                        color=col, ms=4, capsize=2.5, lw=1.2)
            ss = v.get('seed_sensitivity')
            if ss:
                ax.plot([ss['lo'], ss['hi']], [i + 0.05, i + 0.05], color=col, lw=0.8, alpha=0.6)
        if v1:
            ax.errorbar(v1['skill'], i + 0.18, xerr=[[v1['skill'] - v1['lo']], [v1['hi'] - v1['skill']]],
                        fmt='s', mfc='white', color=col, ms=3.5, capsize=2.5, lw=1.0)
    ax.axvline(0, color='k', lw=0.7)
    ax.set_yticks(range(len(rows)), [r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel('Brier skill $1-B_A/B_B$ (test, $r=0$)')
    ax.grid(axis='x', alpha=0.3)
    ax.set_title('Paired project bootstrap')
    for a, col, mk in (('jepa_dist', '#d62728', '^'), ('sup_dist', '#756bb1', 's')):
        for sub, ls, fill in (('bracketed', '-', None), ('one_sided', '--', 'white')):
            pts = [(r, exploratory.get(f'test_r{int(r)}|{a}_vs_{comparator}|{sub}')) for r in THIN_RADII]
            pts = [(r, e) for r, e in pts if e]
            if not pts:
                continue
            x = np.array([r for r, _ in pts]) + (4 if a == 'sup_dist' else -4)
            y = np.array([e['skill'] for _, e in pts])
            err = np.array([[e['skill'] - e['lo'] for _, e in pts], [e['hi'] - e['skill'] for _, e in pts]])
            bx.errorbar(x, y, yerr=err, color=col, ls=ls, marker=mk, ms=3.5, mfc=fill or col, capsize=2, lw=1.1,
                        label=f'{LABEL[a]}, {sub.replace("_", "-")}')
    bx.axhline(0, color='k', lw=0.7)
    bx.set_xticks(THIN_RADII)
    bx.set_xlabel('Thinning radius $r$ (m)')
    bx.set_ylabel(f'Skill over {LABEL[comparator]}')
    bx.set_title('Skill over the comparator by spacing')
    bx.grid(alpha=0.3)
    bx.legend(frameon=False, fontsize=6.5, loc='upper center', bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    out = _png(fig)
    plt.close(fig)
    return out


CLASS_COLORS = ['#9e9e9e', '#f6e8a6', '#cdb86a', '#e9a35f', '#a0522d', '#a6cee3', '#4a90c8', '#123f73', '#e7a9c9']
CLASS_NAMES = ['Fill', 'Alluvial soil', 'Colluvial soil', 'Weathered soil', 'Weathered rock', 'Soft rock',
               'Medium rock', 'Hard rock', 'Other']


def bias_figure(root):
    """Learned attention prior of SD-JEPA and of the supervised control (seed 0), from the checkpoints."""
    import torch
    from .common import NBIN as NB, DZ as dz
    from .train import load_model
    plt = _mpl()
    sel = json.loads((Path(root) / 'develop' / 'selection.json').read_text())
    r = np.geomspace(1, 1000, 50)
    th = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    dxy = np.stack([np.outer(r, np.cos(th)), np.outer(r, np.sin(th))], -1).reshape(1, -1, 2)
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    head_cols = ['#1b9e77', '#d95f02', '#7570b3', '#e7298a']
    out_stats = {}
    for v, ls in (('jepa_dist', '-'), ('sup_dist', '--')):
        runs = sel['neural'].get(v, {}).get('runs')
        if not runs:
            continue
        model, _ = load_model(str(Path(runs[0]) / 'best.pt'), torch.device('cpu'))
        with torch.no_grad():
            B = model.bias(torch.tensor(dxy, dtype=torch.float32)).numpy()[0]      # [H, NB, N*NB]
        H = B.shape[0]
        B = B.reshape(H, NB, len(r), len(th), NB).mean(3)                         # [H, q, R, k]
        q = NB // 2
        same = B[:, q, :, q]                                                      # [H, R]
        rel = same - same[:, :1]
        i50 = int(np.argmin(np.abs(r - 50)))
        prof = B[:, q, i50, :] - B[:, q, i50, q:q + 1]                              # [H, k]
        dzs = (np.arange(NB) - q) * dz
        for h in range(H):
            ax.plot(r, rel[h], color=head_cols[h % 4], ls=ls, lw=1.2,
                    label=f'head {h + 1}' if v == 'jepa_dist' else None)
            bx.plot(dzs, prof[h], color=head_cols[h % 4], ls=ls, lw=1.2)
        out_stats[v] = dict(rel_bias_at_m={str(int(x)): rel[:, int(np.argmin(np.abs(r - x)))].round(3).tolist()
                                            for x in (10, 50, 100, 200, 500, 1000)})
    ax.set_xscale('log')
    ax.axhline(0, color='k', lw=0.6)
    ax.set_xlabel('Horizontal distance of the context hole (m)')
    ax.set_ylabel('Attention bias relative to 1 m')
    ax.set_title('Same depth: bias against horizontal distance')
    ax.grid(alpha=0.3)
    ax.plot([], [], color='k', ls='-', label='SD-JEPA')
    ax.plot([], [], color='k', ls='--', label='Supervised control')
    ax.legend(frameon=False, fontsize=6.5, ncol=2)
    bx.axhline(0, color='k', lw=0.6)
    bx.axvline(0, color='k', lw=0.6)
    bx.set_xlabel('Depth of context cell minus depth of query cell (m)')
    bx.set_ylabel('Bias relative to same depth')
    bx.set_title('Hole 50 m away: bias against depth offset (query at 20 m)')
    bx.grid(alpha=0.3)
    fig.tight_layout()
    out = _png(fig)
    plt.close(fig)
    return out, out_stats


def example_figure(root, cfg, targets=(15.0, 35.0, 70.0, 140.0)):
    """Four development-test queries chosen by a fixed rule (bracketed, two flanks, >= 40 observed bins
    (20 m) in the query and both flanks; nearest-context distance closest to each target): flanking logs, the
    hidden log and the calibrated profiles of the layer-correlation comparator and SD-JEPA."""
    from . import metrics as Mx
    from .common import CENTRES, DZ as dz, K_CONTEXT
    from .stages import context_np, ensemble_raw, hole_arrays, load_predictions
    plt = _mpl()
    from matplotlib.patches import Patch
    from matplotlib.transforms import blended_transform_factory
    root = Path(root)
    sel = json.loads((root / 'develop' / 'selection.json').read_text())
    cal = json.loads((root / 'develop' / 'calibration.json').read_text())
    comp = sel['comparator']
    atlas = load_npz(root / 'prepare' / 'atlas.npz')
    aux = hole_arrays(atlas)
    qd = load_npz(root / 'prepare' / 'queries_devtest.npz')
    c = context_np(atlas, aux, qd, 0.0)
    conv, _ = load_predictions(root / cfg.get('baseline_stage', 'baselines') / 'preds_devtest_r0.npz')
    zs = [load_npz(Path(run) / 'preds' / 'devtest_r0.npz') for run in sel['neural']['jepa_dist']['runs']]
    p_nn = Mx.temper(ensemble_raw(zs)['prob'], cal['jepa_dist']['temperature'])
    p_cv = Mx.temper(conv[comp]['prob'].astype(np.float32), cal[comp]['temperature'])
    truth = atlas['cls'][qd['q']]
    K = c['ctx'].shape[1]
    idx = np.arange(K)[None, :]
    valid = c['ctx'] >= 0
    left = np.where(valid & (c['side'] < 0), idx, K).min(1)
    right = np.where(valid & (c['side'] > 0), idx, K).min(1)
    nobs = lambda rows: (atlas['cls'][rows] >= 0).sum(-1)
    lh = c['ctx'][np.arange(len(left)), np.minimum(left, K - 1)]
    rh = c['ctx'][np.arange(len(right)), np.minimum(right, K - 1)]
    for thr in (40, 10, 1):                       # 20 m of log where available (synthetic tests: fewer)
        ok = qd['bracketed'] & (left < K) & (right < K) & ((truth >= 0).sum(1) >= thr) & \
            (nobs(np.maximum(lh, 0)) >= thr) & (nobs(np.maximum(rh, 0)) >= thr) & np.isfinite(c['nn'])
        if ok.any():
            break
    cand = np.flatnonzero(ok)
    if not len(cand):
        return None, []
    chosen = []
    for t in targets:
        rest = [i for i in cand if i not in chosen]
        if rest:
            chosen.append(min(rest, key=lambda i: (abs(c['nn'][i] - t), i)))
    ncol = 2 if len(chosen) > 1 else 1
    nrow = int(np.ceil(len(chosen) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2, 3.6 * nrow), squeeze=False)
    for ax in axes.flat[len(chosen):]:
        ax.axis('off')
    axes = axes.flatten()
    meta = []
    for ax, i in zip(axes, chosen):
        cols = [('L', atlas['cls'][lh[i]], c['dist'][i, left[i]]), ('Query', truth[i], None),
                ('R', atlas['cls'][rh[i]], c['dist'][i, right[i]])]
        deepest = max(int(np.flatnonzero(col >= 0).max()) if (col >= 0).any() else 0 for _, col, _ in cols)
        zmax = min((deepest + 3) * dz, 40.0)
        top = blended_transform_factory(ax.transData, ax.transAxes)   # labels above the frame
        x = 0.0
        for name, col, d in cols:
            for b in range(len(col)):
                if col[b] >= 0:
                    ax.add_patch(plt.Rectangle((x, b * dz), 0.8, dz, color=CLASS_COLORS[col[b]], lw=0))
            ax.text(x + 0.4, 1.01, name if d is None else f'{name}\n{d:.0f} m', ha='center', va='bottom', fontsize=7,
                    transform=top)
            x += 1.0
        short = {'gc': 'GC', 'ik': 'IK', 'idw': 'IDW', 'nearest': 'NN', 'prior': 'Prior'}.get(comp, comp)
        for name, prob in ((short, p_cv[i]), ('JEPA', p_nn[i])):
            cum = np.zeros(len(prob))
            for k in range(prob.shape[1]):
                ax.barh(CENTRES, prob[:, k] * 0.8, left=x + cum * 0.8, height=dz, color=CLASS_COLORS[k], lw=0)
                cum += prob[:, k]
            bs = float(Mx.brier(prob[None], truth[i][None])[0])
            ax.text(x + 0.4, 1.01, f'{name}\nB={bs:.2f}', ha='center', va='bottom', fontsize=7, transform=top)
            x += 1.0
        ax.set_xlim(-0.1, x)
        ax.set_ylim(zmax, -0.5)
        ax.set_xticks([])
        ax.set_ylabel('Depth below collar (m)')
        ax.set_title(f'Nearest context hole {c["nn"][i]:.0f} m', fontsize=8, pad=22)
        meta.append(dict(row=int(i), nn=float(c['nn'][i]), left_m=float(c['dist'][i, left[i]]),
                         right_m=float(c['dist'][i, right[i]])))
    fig.legend(handles=[Patch(color=CLASS_COLORS[k], label=CLASS_NAMES[k]) for k in range(len(CLASS_NAMES))],
               loc='lower center', ncol=5, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout()
    out = _png(fig)
    plt.close(fig)
    return out, meta


# ----------------------------------------------------------------------------- secondary tables
SPACING = ['0-25', '25-50', '50-100', '100-200', '>200']
DEVDIST = [('0', '50'), ('50', '200'), ('200', '1000'), ('1000', 'inf')]


def _b(res, key, m, sub, field='brier'):
    r = res.get(key, {}).get(m, {}).get(sub) or {}
    return r.get(field) if r.get('n_queries') else None


def _tex_escape(x):
    return re.sub(r'(?<!\\)%', r'\\%', str(x))


def _tex_tabular(caption, label, head, rows, align=None, resize=False):
    head = [_tex_escape(h) for h in head]
    rows = [[_tex_escape(c) for c in r] for r in rows]
    align = align or 'l' + 'r' * (len(head) - 1)
    out = ['\\begin{table}[t]', '\\centering', '\\small', f'\\caption{{{caption}}}', f'\\label{{{label}}}']
    out += ['\\resizebox{\\textwidth}{!}{%'] if resize else []
    out += [f'\\begin{{tabular}}{{{align}}}', '\\toprule', ' & '.join(head) + ' \\\\', '\\midrule']
    out += [' & '.join(r) + ' \\\\' for r in rows]
    out += ['\\bottomrule', '\\end{tabular}' + ('}' if resize else ''), '\\end{table}']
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
    order = lambda k: (int(k.split('|')[0].replace('test_r', '')), k.split('|')[1], k.split('|')[2])
    for k in sorted(expl, key=order):
        key, pair, sub = k.split('|')
        a, b = pair.split('_vs_')
        e = expl[k]
        rows.append([key.replace('test_r', '') + ' m', LABEL.get(a, a), LABEL.get(b, b), sub.replace('_', '-'),
                     f"{e['skill']:+.4f}", f"[{e['lo']:+.4f}, {e['hi']:+.4f}]",
                     f"{e['better_projects']}/{e['worse_projects']}", str(e['projects'])])
    return ['Radius', 'A', 'B', 'Support', 'Skill of A', '95% CI', 'A better / worse', 'Projects'], rows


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
    files['bias.pdf'], bias_stats = bias_figure(root)
    ex, example_meta = example_figure(root, cfg)
    if ex is not None:
        files['examples_devtest.pdf'] = ex
    md += ['### Learned attention bias (relative to a hole 1 m away, same depth; per head)',
           '```json', json.dumps(bias_stats, indent=1), '```',
           '### Example queries (development test, fixed rule)', '```json', json.dumps(example_meta), '```', '']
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
            'tab:test_expl', h, r, 'llllrrrr', resize=True)
        ss = {h_: conf[h_].get('seed_sensitivity') for h_ in ('H1', 'H2')}
        md += ['Seed sensitivity: ' + json.dumps(ss), '']
        files['spacing_test.pdf'] = spacing_figure(t['results'], 'test', 'Test')
        files['skill_test.pdf'] = skill_figure(conf, t['exploratory'], t['comparator'])
        save_json(out / 'test_summary.json', dict(confirmatory=conf, comparator=t['comparator'],
                                                  test_pool=t.get('test_pool')))
    text = '\n'.join(md)
    (out / 'RESULTS.md').write_text(text)
    for k, v in tex.items():
        (out / k).write_text(v)
    for k, v in files.items():
        (out / k).write_bytes(base64.b64decode(v))
    return dict(markdown=text, tex=tex, figures=files)
