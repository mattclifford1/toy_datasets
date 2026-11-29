"""Figures and tables of the chest X-ray datasets report, written into the paper repo.

Usage: paper_figures.py [PAPER_DIR]
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from PIL import Image

from common import FINDINGS, GROUPS, RESULTS, cached_pixels, member, nih_table, problem_rows
from data_loaders.loaders.external_loaders.chest_xray import NIHChestXray14Loader

PAPER = Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[3] / 'papers' / 'datasets-ray'
FIGURES, TABLES = PAPER / 'figures', PAPER / 'tables'
BLUE, ORANGE, GREY, INK, MUTED, GRID = '#257de0', '#f47230', '#9c9c9c', '#191919', '#666666', '#e7e7e7'
BLUES = LinearSegmentedColormap.from_list('blues', ['#ffffff', '#cce3fd', '#519ced', '#0e3d7e'])
DIVERGING = LinearSegmentedColormap.from_list('diverging', [BLUE, '#efefef', ORANGE])

#: Share of 50 reviewed images per label a radiologist agreed with (permissive, strict), Oakden-Rayner 2020, Table 2.
LABEL_ACCURACY = {
    'Consolidation': (80, 66), 'Atelectasis': (80, 50), 'Infiltration': (66, 36), 'Pneumonia': (60, 50),
    'Edema': (76, 40), 'Nodule': (76, 64), 'Mass': (64, 46), 'Pneumothorax': (90, 90), 'Effusion': (74, 70),
    'Pleural Thickening': (84, 52), 'Emphysema': (14, 10), 'Cardiomegaly': (70, 52), 'Fibrosis': (46, 26),
    'Hernia': (94, 78), 'No Finding': (76, 62)}
#: Percentage of the 187,641 CheXpert training studies labelled (positive, uncertain), Irvin et al. 2019, Table 1.
CHEXPERT = {
    'No Finding': (8.86, 0.0), 'Enlarged Cardiomediastinum': (4.81, 5.41), 'Cardiomegaly': (12.26, 3.52),
    'Lung Lesion': (3.65, 0.57), 'Lung Opacity': (49.39, 2.31), 'Edema': (26.06, 6.17),
    'Consolidation': (6.78, 12.78), 'Pneumonia': (2.44, 8.34), 'Atelectasis': (15.63, 15.66),
    'Pneumothorax': (9.23, 1.42), 'Pleural Effusion': (40.34, 5.02), 'Pleural Other': (1.30, 0.94),
    'Fracture': (3.87, 0.26), 'Support Devices': (56.40, 0.48)}
SHARED = {'No Finding': 'No Finding', 'Atelectasis': 'Atelectasis', 'Cardiomegaly': 'Cardiomegaly',
          'Consolidation': 'Consolidation', 'Edema': 'Edema', 'Effusion': 'Pleural Effusion',
          'Pneumonia': 'Pneumonia', 'Pneumothorax': 'Pneumothorax'}

plt.rcParams.update({
    'font.size': 8, 'axes.titlesize': 8, 'axes.labelsize': 8, 'xtick.labelsize': 7, 'ytick.labelsize': 7,
    'legend.fontsize': 7, 'legend.frameon': False, 'axes.spines.top': False, 'axes.spines.right': False,
    'axes.edgecolor': '#c2c2c2', 'axes.labelcolor': MUTED, 'xtick.color': MUTED, 'ytick.color': MUTED,
    'text.color': INK, 'axes.titlecolor': INK, 'grid.color': GRID, 'grid.linewidth': 0.6, 'axes.axisbelow': True,
    'savefig.bbox': 'tight', 'savefig.dpi': 200, 'pdf.fonttype': 42})


def save(fig, name):
    fig.savefig(FIGURES / name)
    plt.close(fig)


def write_table(name, columns, header, rows, groups=None):
    """Write a booktabs tabular with column spec `columns`; `groups` is a raw line of spanning headers."""
    lines = [rf'\begin{{tabular}}{{{columns}}}', r'\toprule', *([groups] if groups else []),
             ' & '.join(header) + r' \\', r'\midrule']
    lines += [' & '.join(str(cell) for cell in row) + r' \\' if row else r'\midrule' for row in rows]
    (TABLES / name).write_text('\n'.join(lines + [r'\bottomrule', r'\end{tabular}']) + '\n')


def ratio(negatives, positives):
    value = negatives / positives
    return f'{value:.0f}:1' if value >= 10 else f'{value:.1f}:1'


def percent_ticks(axis):
    """Plain-number ticks on a log axis of percentages."""
    axis.set_major_locator(matplotlib.ticker.FixedLocator([0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50]))
    axis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda value, _: f'{value:g}'))
    axis.set_minor_locator(matplotlib.ticker.NullLocator())


def dumbbell(ax, labels, left, right, names):
    """Two prevalences per label on a log axis, joined by a line."""
    y = np.arange(len(labels))[::-1]
    ax.hlines(y, np.minimum(left, right), np.maximum(left, right), color='#c2c2c2', lw=1.2, zorder=1)
    ax.scatter(left, y, s=22, color=BLUE, label=names[0], zorder=2)
    ax.scatter(right, y, s=22, color=ORANGE, label=names[1], zorder=2)
    ax.set_xscale('log')
    percent_ticks(ax.xaxis)
    ax.set_yticks(y, labels)
    ax.grid(axis='x')
    ax.set_xlabel('share of images (%)')
    ax.legend(loc='lower left', bbox_to_anchor=(0, 1), ncols=2, handletextpad=0.2, columnspacing=1)


# ---------------------------------------------------------------------- data
table, root = nih_table()
labels = {f: table[f].to_numpy() == 1 for f in FINDINGS + ['No Finding']}
healthy, first, ap, test = labels['No Finding'], table['first'].to_numpy(), table['ap'].to_numpy(), table['test'].to_numpy()
order = sorted(FINDINGS, key=lambda f: -labels[f].sum())
FIGURES.mkdir(parents=True, exist_ok=True)
TABLES.mkdir(parents=True, exist_ok=True)


# ------------------------------------------------------------ what they look like
def figure_samples():
    pixels = cached_pixels(root, 128)
    rng = np.random.default_rng(0)
    alone = table[FINDINGS].eq(1).sum(axis=1).to_numpy() <= 1
    names = ['No Finding'] + order
    fig, axes = plt.subplots(len(names), 8, figsize=(6.6, 0.83 * len(names)), gridspec_kw=dict(wspace=0.03, hspace=0.03))
    for i, name in enumerate(names):
        for j, view in enumerate([False] * 4 + [True] * 4):
            ax = axes[i, j]
            ax.set_xticks([]), ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            pool = np.flatnonzero(labels[name] & alone & (ap == view))
            ax.imshow(pixels[rng.choice(pool)].reshape(128, 128), cmap='gray', vmin=0, vmax=255)
        axes[i, 0].set_ylabel(name, rotation=0, ha='right', va='center', color=INK)
    fig.text(0.32, 0.89, 'PA (standing, back to front)', ha='center')
    fig.text(0.71, 0.89, 'AP (usually portable, bedside)', ha='center')
    save(fig, 'samples.png')


def figure_resolution():
    boxes = pd.read_csv(root / 'BBox_List_2017.csv', usecols=range(6), skiprows=1, names=['file', 'finding', 'x', 'y', 'w', 'h'])
    loader = NIHChestXray14Loader()
    boxes = boxes.assign(area=boxes['w'] * boxes['h']).sort_values(['area', 'file'])
    chosen = [(part := boxes[boxes['finding'] == f]).iloc[len(part) // 2] for f in ('Cardiomegaly', 'Effusion', 'Nodule')]
    paths = loader.locate(root, pd.Series([box['file'] for box in chosen]))
    fig, axes = plt.subplots(3, 4, figsize=(6.6, 5.0), gridspec_kw=dict(wspace=0.04, hspace=0.04))
    for row, (box, path) in enumerate(zip(chosen, paths)):
        image = Image.open(path).convert('L')
        for col, side in enumerate((1024, 224, 128, 64)):
            ax = axes[row, col]
            ax.imshow(image.resize((side, side), Image.BILINEAR), cmap='gray', vmin=0, vmax=255)
            scale = side / 1024
            ax.add_patch(plt.Rectangle((box['x'] * scale, box['y'] * scale), box['w'] * scale, box['h'] * scale,
                                       fill=False, edgecolor=ORANGE, lw=1))
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(f'{side} x {side}')
        axes[row, 0].set_ylabel(box['finding'], color=INK)
    save(fig, 'resolution.png')


def figure_mean_images():
    pixels = cached_pixels(root, 64)
    means = {}
    for name in ('No Finding', 'Cardiomegaly', 'Effusion'):
        rows = np.flatnonzero(labels[name] & first & ~ap)
        means[name] = pixels[rows].astype(np.float32).mean(0).reshape(64, 64) / 255
    panels = [('No Finding', means['No Finding'], 'gray'),
              ('Cardiomegaly', means['Cardiomegaly'], 'gray'),
              ('Cardiomegaly\nminus No Finding', means['Cardiomegaly'] - means['No Finding'], DIVERGING),
              ('Effusion', means['Effusion'], 'gray'),
              ('Effusion\nminus No Finding', means['Effusion'] - means['No Finding'], DIVERGING)]
    fig, axes = plt.subplots(1, 5, figsize=(6.6, 1.75), gridspec_kw=dict(wspace=0.06))
    for ax, (title, image, cmap) in zip(axes, panels):
        limits = dict(vmin=0, vmax=1) if cmap == 'gray' else dict(vmin=-0.12, vmax=0.12)
        ax.imshow(image, cmap=cmap, **limits)
        ax.set_title(title, fontsize=6.5)
        ax.set_xticks([]), ax.set_yticks([])
    save(fig, 'mean_images.png')


def figure_pixel_space():
    """The two leading principal components of first-per-patient images, and how well 64 of them give away the view."""
    from sklearn.decomposition import PCA
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import train_test_split
    rows = np.flatnonzero(first)
    flat = cached_pixels(root, 64)[rows].astype(np.float32) / 255
    train, held_out = train_test_split(np.arange(len(rows)), test_size=0.3, random_state=0)
    pca = PCA(64, random_state=0).fit(flat[train])
    z = pca.transform(flat)
    scale = z[train].std(0)
    aucs = {}
    for name, y in (('view', ap[rows]), ('Cardiomegaly', labels['Cardiomegaly'][rows]), ('Effusion', labels['Effusion'][rows])):
        model = LogisticRegression(max_iter=500, class_weight='balanced').fit(z[train] / scale, y[train])
        aucs[name] = roc_auc_score(y[held_out], model.predict_proba(z[held_out] / scale)[:, 1])
    shown = np.random.default_rng(0).choice(len(rows), 6000, replace=False)
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), sharex=True, sharey=True, gridspec_kw=dict(wspace=0.05))
    panels = [('view of the film', ap[rows], 'AP', 'PA'), ('cardiomegaly', labels['Cardiomegaly'][rows], 'cardiomegaly', 'other'),
              ('effusion', labels['Effusion'][rows], 'effusion', 'other')]
    for ax, (title, y, positive, negative) in zip(axes, panels):
        ax.scatter(*z[shown][~y[shown], :2].T, s=2, color=BLUE if title.startswith('view') else '#c2c2c2', label=negative, rasterized=True)
        ax.scatter(*z[shown][y[shown], :2].T, s=3, color=ORANGE, label=positive, rasterized=True)
        ax.set_title(title, pad=20)
        ax.set_xticks([]), ax.set_yticks([])
        ax.legend(loc='lower center', bbox_to_anchor=(0.5, 0.97), ncol=2, markerscale=3, handletextpad=0.1, columnspacing=1)
    axes[0].set_ylabel('second component')
    axes[1].set_xlabel('first principal component')
    save(fig, 'pixel_space.pdf')
    explained = pca.explained_variance_ratio_
    return (f'pixel space, first images: 2 components hold {100 * explained[:2].sum():.0f}% of the variance, 64 hold '
            f'{100 * explained.sum():.0f}%; logistic regression on 64 components, 70/30 split: '
            + ', '.join(f'{name} AUC {auc:.3f}' for name, auc in aucs.items()))


# ------------------------------------------------------------------- statistics
def figure_prevalence():
    y = np.arange(len(order))[::-1]
    every = np.array([labels[f].sum() for f in order])
    firsts = np.array([(labels[f] & first).sum() for f in order])
    fig, ax = plt.subplots(figsize=(6.2, 3.9))
    ax.barh(y + 0.2, every, height=0.36, color=BLUE, label=f'all {len(table):,} images')
    ax.barh(y - 0.2, firsts, height=0.36, color=ORANGE, label=f'first image of each of the {first.sum():,} patients')
    for yi, a, b in zip(y, every, firsts):
        ax.text(a * 1.08, yi + 0.2, f'{a:,}  ({ratio(len(table) - a, a)})', va='center', fontsize=6, color=MUTED)
        ax.text(b * 1.08, yi - 0.2, f'{b:,}  ({ratio(first.sum() - b, b)})', va='center', fontsize=6, color=MUTED)
    ax.set_xscale('log')
    ax.set_xlim(40, 2e5)
    ax.set_yticks(y, order)
    ax.set_xlabel('images with the finding (imbalance against every other image in brackets)')
    ax.grid(axis='x')
    ax.legend(loc='lower right')
    save(fig, 'prevalence.pdf')


def figure_cooccurrence():
    matrix = np.array([[labels[b][labels[a]].mean() if a != b else 0 for b in order] for a in order])
    others = np.array([(labels[f] & (table[FINDINGS].eq(1).sum(axis=1).to_numpy() == 1)).sum() / labels[f].sum() for f in order])
    fig, (ax, side) = plt.subplots(1, 2, figsize=(6.6, 4.3), gridspec_kw=dict(width_ratios=[5, 1], wspace=0.04))
    ax.imshow(matrix, cmap=BLUES, vmin=0, vmax=0.45)
    for i in range(len(order)):
        for j in range(len(order)):
            if i != j and matrix[i, j] >= 0.05:
                ax.text(j, i, f'{100 * matrix[i, j]:.0f}', ha='center', va='center', fontsize=6,
                        color='white' if matrix[i, j] > 0.28 else INK)
    ax.set_xticks(range(len(order)), order, rotation=45, ha='right')
    ax.set_yticks(range(len(order)), order)
    ax.set_xlabel('... also carry this finding (%)')
    ax.set_ylabel('images with this finding ...')
    ax.set_aspect('auto')
    side.barh(np.arange(len(order)), 100 * others, color=BLUE, height=0.7)
    for i, value in enumerate(others):
        side.text(100 * value + 2, i, f'{100 * value:.0f}', va='center', fontsize=6, color=MUTED)
    side.set_ylim(len(order) - 0.5, -0.5)
    side.set_yticks([])
    side.set_xlim(0, 65)
    side.set_xlabel('carry it alone (%)')
    save(fig, 'cooccurrence.pdf')


def figure_shifts():
    names = ['No Finding'] + order
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True, gridspec_kw=dict(wspace=0.08))
    dumbbell(axes[0], names, [100 * labels[f][~ap].mean() for f in names], [100 * labels[f][ap].mean() for f in names],
             ('PA films', 'AP films'))
    dumbbell(axes[1], names, [100 * labels[f][~test].mean() for f in names], [100 * labels[f][test].mean() for f in names],
             ('official train', 'official test'))
    save(fig, 'shifts.pdf')


def figure_patients():
    per_patient = table.groupby('patient').size()
    bins = [(1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 50), (51, 10 ** 6)]
    names = ['1', '2', '3-5', '6-10', '11-20', '21-50', '51+']
    in_bin = [per_patient.between(lo, hi) for lo, hi in bins]
    follow = table['followup'].to_numpy()
    follow_bins = [(0, 0), (1, 1), (2, 2), (3, 5), (6, 10), (11, 20), (21, 10 ** 6)]
    follow_names = ['first', '2nd', '3rd', '4-6', '7-11', '12-21', '22+']
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.3), gridspec_kw=dict(wspace=0.42))
    axes[0].bar(names, [100 * m.mean() for m in in_bin], color=BLUE, width=0.7)
    axes[0].set(xlabel='images per patient', ylabel='share of patients (%)')
    axes[1].bar(names, [100 * per_patient[m].sum() / len(table) for m in in_bin], color=BLUE, width=0.7)
    axes[1].set(xlabel='images per patient', ylabel='share of images (%)')
    for name, color in (('Any finding', GREY), ('Effusion', BLUE), ('Cardiomegaly', ORANGE)):
        y = member(table, GROUPS[name])
        axes[2].plot(follow_names, [100 * y[(follow >= lo) & (follow <= hi)].mean() for lo, hi in follow_bins],
                     color=color, lw=2, marker='o', ms=3.5)
        axes[2].text(6.2, 100 * y[follow >= 21].mean(), name.replace('Any finding', 'any'), va='center', fontsize=6)
    axes[2].set(xlabel="position in the patient's sequence", ylabel='share of images (%)', yscale='log', xlim=(-0.4, 8.3))
    percent_ticks(axes[2].yaxis)
    for ax in axes:
        ax.grid(axis='y')
        ax.tick_params(axis='x', labelsize=6, rotation=40)
    save(fig, 'patients.pdf')


def table_findings():
    rows = []
    count = table[FINDINGS].eq(1).sum(axis=1).to_numpy()
    for name in order + ['No Finding']:
        y = labels[name]
        alone = '--' if name == 'No Finding' else f'{100 * (y & (count == 1)).sum() / y.sum():.0f}'
        rows.append([name, f'{y.sum():,}', f'{100 * y.mean():.1f}', ratio((~y).sum(), y.sum()),
                     '--' if name == 'No Finding' else ratio(healthy.sum(), y.sum()), alone,
                     f'{(y & first).sum():,}', ratio((~y & first).sum(), (y & first).sum()),
                     f'{table["age"][y].median():.0f}', f'{100 * table["male"][y].mean():.0f}'])
    write_table('findings.tex', 'lrrrrrrrrr',
                ['Finding', 'Images', r'\%', 'vs rest', 'vs healthy', r'Alone \%', 'Images', 'vs rest', 'Age', r'Male \%'], rows,
                groups=r' & \multicolumn{5}{c}{All images} & \multicolumn{2}{c}{First per patient} & & \\'
                       r' \cmidrule(lr){2-6} \cmidrule(lr){7-8}')


def table_constructions():
    options = {
        'Against the rest, all views': dict(view=None),
        'Against the rest, PA only': dict(view='PA'),
        'Against healthy, PA only': dict(negative='No Finding', view='PA'),
        'Against healthy, PA only, single-finding images': dict(negative='No Finding', view='PA', exclusive=True),
        'Against effusion, PA only': dict(negative='Effusion', view='PA'),
        'Against the rest, PA only, every image of every patient': dict(view='PA', one_per_patient=False),
    }
    rows = []
    for name, extra in options.items():
        y = problem_rows(table, positive='Cardiomegaly', **extra)[1]
        rows.append([name, f'{y.sum():,}', f'{(1 - y).sum():,}', ratio((1 - y).sum(), y.sum())])
    write_table('constructions.tex', 'lrrr', ['Construction', 'Positives', 'Negatives', 'Ratio'], rows)


# -------------------------------------------------------------------- learnability
def summary(name):
    frame = pd.read_csv(RESULTS / name)
    return frame.drop(columns='seed').groupby(['kind', 'setup'], sort=False).agg(['mean', 'std'])


def figure_learnability():
    small, large = (summary(f'learnability_{r}px.csv').loc['vs rest'] for r in (64, 128))
    names = sorted(FINDINGS, key=lambda f: small.loc[f, ('auc_pa', 'mean')])
    y = np.arange(len(names))
    fig, (ax, side) = plt.subplots(1, 2, figsize=(6.6, 3.5), sharey=True, gridspec_kw=dict(width_ratios=[3, 2], wspace=0.06))
    ax.scatter(small.loc[names, ('auc', 'mean')], y, s=16, color=GREY, label='all views, 64 px')
    ax.scatter(small.loc[names, ('auc_pa', 'mean')], y, s=24, color=BLUE, label='PA only, 64 px')
    ax.scatter(large.loc[names, ('auc_pa', 'mean')], y, s=24, color=ORANGE, label='PA only, 128 px')
    ax.set_yticks(y, names)
    ax.set_xlabel('test ROC AUC, finding against every other image')
    ax.set_xlim(0.55, 0.96)
    ax.set_xticks(np.arange(0.6, 0.91, 0.1))
    ax.grid(axis='x')
    ax.legend(loc='lower left', bbox_to_anchor=(-0.02, 1), ncols=3, handletextpad=0.1, columnspacing=0.6)
    side.barh(y, [LABEL_ACCURACY[f][0] for f in names], color=BLUE, height=0.6, label='permissive')
    side.scatter([LABEL_ACCURACY[f][1] for f in names], y, s=20, color=ORANGE, zorder=3, label='strict')
    side.set_xlabel('labels a radiologist agreed with (%)')
    side.set_xlim(0, 100)
    side.grid(axis='x')
    side.legend(loc='lower left', bbox_to_anchor=(0, 1), ncols=2, handletextpad=0.3, columnspacing=1)
    save(fig, 'learnability.pdf')


def learnability_tables():
    small, large = summary('learnability_64px.csv'), summary('learnability_128px.csv')
    shortcuts = pd.read_csv(RESULTS / 'metadata_shortcuts.csv').set_index('setup')

    def cell(frame, kind, setup, column):
        return f'{frame.loc[(kind, setup), (column, "mean")]:.2f}'

    rows = []
    for i, name in enumerate(GROUPS):
        if i == len(FINDINGS):
            rows.append([])
        y = member(table, GROUPS[name])
        accuracy = f'{LABEL_ACCURACY[name][0]} / {LABEL_ACCURACY[name][1]}' if name in LABEL_ACCURACY else '--'
        rows.append([name, f'{y.sum():,}', cell(small, 'vs rest', name, 'auc'), cell(small, 'vs rest', name, 'auc_pa'),
                     cell(small, 'vs rest', name, 'auc_ap'), cell(small, 'vs rest', name, 'auc_healthy_pa'),
                     cell(small, 'vs rest', name, 'ap'), cell(large, 'vs rest', name, 'auc'),
                     cell(large, 'vs rest', name, 'auc_pa'), f'{shortcuts.loc[name, "auc_metadata"]:.2f}', accuracy])
    write_table('learnability.tex', 'lrrrrrrrrrr',
                ['Positive class', 'Images', 'All', 'PA', 'AP', r'\shortstack{PA, vs\\healthy}', 'AP score',
                 'All', 'PA', r'\shortstack{No\\image}', r'\shortstack{Label\\correct \%}'], rows)

    rows = []
    for name in list(GROUPS)[len(FINDINGS):]:
        y = member(table, GROUPS[name])
        members = ', '.join(GROUPS[name]) if name != 'Any finding' else 'all fourteen'
        rows.append([name, members, f'{y.sum():,}', ratio((~y).sum(), y.sum()), f'{problem_rows(table, positive=GROUPS[name], view="PA")[1].sum():,}',
                     cell(small, 'vs rest', name, 'auc_pa'), cell(small, 'vs rest', name, 'auc_healthy_pa')])
    write_table('merges.tex', r'l>{\raggedright\arraybackslash}p{3.5cm}rrrrr',
                ['Merged class', 'Findings', 'Images', 'vs rest', r'\shortstack{First PA\\images}',
                 r'\shortstack{AUC\\vs rest}', r'\shortstack{AUC\\vs healthy}'], rows)

    rows = []
    for setup in small.loc['pair'].index:
        frame = small.loc[('pair', setup)]
        rows.append([setup.replace(' vs ', r' \emph{vs} '), f'{frame[("test_pos", "mean")]:.0f} / {frame[("test_neg", "mean")]:.0f}',
                     *(f'{frame[(c, "mean")]:.2f}' for c in ('auc', 'auc_pa', 'auc_ap', 'auc_view')),
                     cell(large, 'pair', setup, 'auc')])
    write_table('pairs.tex', r'>{\raggedright\arraybackslash}p{6.2cm}rrrrrr',
                ['Positive \\emph{vs} negative', 'Test images', 'AUC', 'PA', 'AP', r'\shortstack{View\\alone}',
                 r'\shortstack{AUC\\128 px}'], rows)


def table_shortlist():
    frame = pd.read_csv(RESULTS / 'shortlist.csv').drop(columns='seed').groupby('setup', sort=False).agg(['mean', 'std'])
    rows = []
    for setup, row in frame.iterrows():
        positives, negatives = row[('positives', 'mean')], row[('negatives', 'mean')]
        rows.append([setup.replace('No Finding', 'healthy'), f'{positives:,.0f}', f'{negatives:,.0f}', ratio(negatives, positives),
                     rf'{row[("cnn_auc", "mean")]:.3f} $\pm$ {row[("cnn_auc", "std")]:.3f}', f'{row[("cnn_ap", "mean")]:.2f}',
                     f'{row[("linear_auc", "mean")]:.2f}', f'{row[("linear_ap", "mean")]:.2f}'])
    write_table('shortlist.tex', 'lrrrrrrr',
                ['Problem', 'Positives', 'Negatives', 'Ratio', 'CNN AUC', 'CNN AP', 'Linear AUC', 'Linear AP'], rows)


def figure_minority():
    frame = pd.read_csv(RESULTS / 'minority_curve.csv')
    metrics = [('auc', 'test ROC AUC'), ('ap', 'test average precision'), ('recall', 'minority recall at threshold 0.5')]
    problems = list(frame['problem'].unique())
    fig, axes = plt.subplots(len(problems), 3, figsize=(6.6, 4.0), gridspec_kw=dict(wspace=0.3, hspace=0.5))
    for i, problem in enumerate(problems):
        part = frame[frame['problem'] == problem]
        ticks = part.groupby('minority')['ratio'].mean()
        x = np.arange(len(ticks))
        for j, (metric, title) in enumerate(metrics):
            ax = axes[i, j]
            for method, color in (('natural', BLUE), ('oversampled', ORANGE)):
                stats = part[part['method'] == method].groupby('minority')[metric].agg(['mean', 'std'])
                ax.errorbar(x, stats['mean'], yerr=stats['std'], color=color, lw=2, marker='o', ms=4, capsize=2,
                            label=f'{method} sampling')
            ax.set_xticks(x, [f'{k}\n{r:.0f}:1' for k, r in ticks.items()])
            ax.tick_params(axis='x', labelsize=6)
            ax.grid(axis='y')
            ax.set_title(title if i == 0 else '')
        axes[i, 0].set_ylabel(problem.split(' vs ')[0], color=INK)
        axes[i, 1].set_xlabel('training positives, and the training imbalance')
    axes[0, 0].legend(loc='lower left', bbox_to_anchor=(0, 1.18), ncols=2, handletextpad=0.3, columnspacing=1)
    save(fig, 'minority_curve.pdf')


# ----------------------------------------------------------------------- CheXpert
def figure_cross_dataset():
    fig, ax = plt.subplots(figsize=(4.6, 2.5))
    dumbbell(ax, list(SHARED), [100 * labels[f].mean() for f in SHARED], [CHEXPERT[SHARED[f]][0] for f in SHARED],
             ('NIH ChestX-ray14 (images)', 'CheXpert (studies)'))
    ax.set_xlabel('share labelled positive (%)')
    save(fig, 'cross_dataset.pdf')


def figure_chexpert():
    names = sorted(CHEXPERT, key=lambda f: CHEXPERT[f][0])
    positive, uncertain = (np.array([CHEXPERT[f][i] for f in names]) for i in (0, 1))
    fig, ax = plt.subplots(figsize=(5.2, 3.0))
    ax.barh(names, positive, color=BLUE, height=0.65, label='positive')
    ax.barh(names, uncertain, left=positive, color=ORANGE, height=0.65, edgecolor='white', linewidth=1, label='uncertain')
    for i, (p, u) in enumerate(zip(positive, uncertain)):
        ax.text(p + u + 0.8, i, f'{p:.1f} + {u:.1f}', va='center', fontsize=6, color=MUTED)
    ax.set_xlabel('share of the 187,641 training studies (%)')
    ax.set_xlim(0, 68)
    ax.grid(axis='x')
    ax.legend(loc='lower right')
    save(fig, 'chexpert_labels.pdf')


def headline_numbers():
    count = table[FINDINGS].eq(1).sum(axis=1).to_numpy()
    per_patient = table.groupby('patient').size()
    lines = [
        f'images {len(table)}, patients {table["patient"].nunique()}, PA {(~ap).sum()}, AP {ap.sum()}',
        f'labels per image: 0 {(count == 0).sum()}, 1 {(count == 1).sum()}, 2 {(count == 2).sum()}, 3+ {(count >= 3).sum()}',
        f'images per patient: median {per_patient.median():.0f}, max {per_patient.max()}, single-image patients {(per_patient == 1).sum()}, '
        f'patients with >10 images {(per_patient > 10).sum()} holding {per_patient[per_patient > 10].sum()} images',
        f'official split: train {(~test).sum()} images / {table["patient"][~test].nunique()} patients, '
        f'test {test.sum()} / {table["patient"][test].nunique()}',
        f'No Finding: all {100 * healthy.mean():.1f}%, PA {100 * healthy[~ap].mean():.1f}%, AP {100 * healthy[ap].mean():.1f}%, '
        f'train {100 * healthy[~test].mean():.1f}%, test {100 * healthy[test].mean():.1f}%, first images {100 * healthy[first].mean():.1f}%',
        f'first PA images: {problem_rows(table, positive="Cardiomegaly", view="PA")[0].size}',
        f'age median {table["age"].median():.0f}, male {100 * table["male"].mean():.1f}%',
    ]
    for f in order:
        y = labels[f]
        lines.append(f'{f}: PA {100 * y[~ap].mean():.2f}% AP {100 * y[ap].mean():.2f}% train {100 * y[~test].mean():.2f}% '
                     f'test {100 * y[test].mean():.2f}% first {100 * y[first].mean():.2f}%')
    emphysema, pneumothorax = labels['Emphysema'], labels['Pneumothorax']
    lines.append(f'P(pneumothorax | emphysema) {pneumothorax[emphysema].mean():.2f}, base {pneumothorax.mean():.3f}; '
                 f'median follow-up emphysema {table["followup"][emphysema].median():.0f}, all {table["followup"].median():.0f}')
    lines.append(figure_pixel_space())
    (RESULTS / 'headline_numbers.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


figure_samples()
figure_resolution()
figure_mean_images()
figure_prevalence()
figure_cooccurrence()
figure_shifts()
figure_patients()
table_findings()
table_constructions()
figure_cross_dataset()
figure_chexpert()
headline_numbers()
if (RESULTS / 'learnability_128px.csv').exists():
    figure_learnability()
    learnability_tables()
if (RESULTS / 'shortlist.csv').exists():
    table_shortlist()
if (RESULTS / 'minority_curve.csv').exists():
    figure_minority()
