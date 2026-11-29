"""Shared data access and the small CNN for the NIH ChestX-ray14 analysis scripts."""
from pathlib import Path

import numpy as np
import pandas as pd

from data_loaders.loaders.external_loaders.chest_xray import NIHChestXray14Loader

RESULTS = Path(__file__).parent / 'results'
FINDINGS = list(NIHChestXray14Loader.findings)

#: Single findings and the medically motivated merges, by display name.
GROUPS: dict[str, list[str]] = {
    **{finding: [finding] for finding in FINDINGS},
    'Nodule or mass': ['Nodule', 'Mass'],
    'Airspace opacity': ['Consolidation', 'Infiltration', 'Pneumonia'],
    'Airspace opacity, edema, atelectasis': ['Consolidation', 'Infiltration', 'Pneumonia', 'Edema', 'Atelectasis'],
    'Consolidation or pneumonia': ['Consolidation', 'Pneumonia'],
    'Heart-failure pattern': ['Cardiomegaly', 'Edema', 'Effusion'],
    'Pleural disease': ['Effusion', 'Pleural Thickening'],
    'Pneumothorax or emphysema': ['Pneumothorax', 'Emphysema'],
    'Emphysema or fibrosis': ['Emphysema', 'Fibrosis'],
    'Acute findings': ['Pneumothorax', 'Edema', 'Consolidation', 'Pneumonia', 'Effusion'],
    'Any finding': FINDINGS,
}


def nih_table() -> tuple[pd.DataFrame, Path]:
    """One row per image in cache order, with age, sex, follow-up number and split flags added."""
    loader = NIHChestXray14Loader()
    root = loader.root()
    table = loader.read_table(root)
    raw = pd.read_csv(sorted(root.glob('Data_Entry_2017*.csv'))[-1]).set_index('Image Index').loc[table['file']]
    table['row'] = np.arange(len(table))
    table['age'] = raw['Patient Age'].to_numpy().clip(0, 100)
    table['male'] = (raw['Patient Gender'] == 'M').to_numpy().astype(int)
    table['followup'] = raw['Follow-up #'].to_numpy()
    table['ap'] = (table['view'] == 'AP').to_numpy()
    table['test'] = table['file'].isin(set((root / 'test_list.txt').read_text().split())).to_numpy()
    table['first'] = ~table.duplicated('patient').to_numpy()
    return table, root


def member(table: pd.DataFrame, findings: list[str]) -> np.ndarray:
    """Whether each image carries any of `findings`."""
    return (table[findings] == 1).any(axis=1).to_numpy()


def cached_pixels(root: Path, resolution: int) -> np.ndarray:
    """The loader's uint8 pixel cache, which must already hold every image."""
    assert np.load(root / 'cache' / f'{resolution}px_done.npy').all(), 'load the dataset once at this resolution first'
    return np.load(root / 'cache' / f'{resolution}px.npy', mmap_mode='r')


def problem_rows(table: pd.DataFrame, **options) -> tuple[np.ndarray, np.ndarray]:
    """Cache rows and labels of the binary problem the loader builds from `options`."""
    loader = NIHChestXray14Loader(**options)
    if loader.view:
        table = table[table['view'].str.contains(loader.view, regex=False)]
    if loader.one_per_patient:
        table = table.drop_duplicates('patient')
    y, keep = loader.binary_labels(table)
    return table['row'].to_numpy()[keep], y[keep]


def fit_predict(X, train_rows, targets, test_rows, seed, epochs=12, batch=256, amp=True, steps=None):
    """Train the small CNN on cache rows `train_rows` and return test probabilities, one column per target.

    `X` is the whole cache as a uint8 GPU tensor of shape (images, 1, side, side);
    `steps` fixes the number of updates instead of `epochs`.
    """
    import torch
    import torch.nn as nn

    def block(c_in, c_out):
        return nn.Sequential(nn.Conv2d(c_in, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                             nn.Conv2d(c_out, c_out, 3, padding=1, bias=False), nn.BatchNorm2d(c_out), nn.ReLU(),
                             nn.MaxPool2d(2))

    torch.manual_seed(seed)
    side = X.shape[-1]
    widths = [1, 32, 64, 128, 256] + ([256] if side >= 128 else [])
    net = nn.Sequential(*[block(a, b) for a, b in zip(widths, widths[1:])], nn.AdaptiveAvgPool2d(1),
                        nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, targets.shape[1])).to(X.device)
    rows = torch.from_numpy(np.asarray(train_rows)).to(X.device)
    targets = torch.from_numpy(np.asarray(targets, dtype=np.float32)).to(X.device)
    n_batches = max(len(rows) // batch, 1)
    steps = steps or epochs * n_batches
    opt = torch.optim.AdamW(net.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-3, total_steps=steps)
    scaler = torch.amp.GradScaler(enabled=amp)
    pad, step = side // 16, 0
    net.train()
    while step < steps:
        perm = torch.randperm(len(rows), device=X.device)
        for i in range(min(n_batches, steps - step)):
            idx = perm[i * batch:(i + 1) * batch]
            dy, dx = torch.randint(-pad, pad + 1, (2,)).tolist()
            xb = torch.roll(X[rows[idx]].float().div_(255), (dy, dx), (2, 3))
            with torch.autocast('cuda', dtype=torch.float16, enabled=amp):
                loss = nn.functional.binary_cross_entropy_with_logits(net(xb).float(), targets[idx])
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
    net.eval()
    rows = torch.from_numpy(np.asarray(test_rows)).to(X.device)
    with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16, enabled=amp):
        return torch.cat([net(X[rows[i:i + 1024]].float().div_(255)).float().sigmoid().cpu()
                          for i in range(0, len(rows), 1024)]).numpy()


def gpu_cache(root: Path, resolution: int):
    """The whole pixel cache on the GPU as uint8, shape (images, 1, side, side)."""
    import torch
    pixels = torch.from_numpy(np.ascontiguousarray(cached_pixels(root, resolution)))
    return pixels.view(-1, 1, resolution, resolution).to('cuda')
