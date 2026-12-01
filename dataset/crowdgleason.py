"""CrowdGleason: one client per marker, with disjoint training image ownership.

Labels 0/1/2/3 denote non-cancer / Gleason pattern 3/4/5. -1 means no usable
annotation. MV/DS/GLAD/MACE are reference labels, never training replacements.
"""
import csv
import logging
import random
from pathlib import Path

import numpy as np
from PIL import Image
from torch.utils.data import Dataset


REFERENCES = ('MV', 'DS', 'GLAD', 'MACE')
MARKERS = tuple('marker%d' % i for i in range(1, 8))


def _integer_label(value, allowed, path, line, column):
    try:
        label = int(value)
    except (TypeError, ValueError):
        raise ValueError('%s:%d: %s must be an integer, got %r' %
                         (path, line, column, value)) from None
    if label not in allowed:
        raise ValueError('%s:%d: %s=%s is outside %s' %
                         (path, line, column, label, sorted(allowed)))
    return label


def read_cg_split(label_dir, image_root, split, check_files=True):
    """Read exact patch IDs; never infer missing labels or merge image identities."""
    path = Path(label_dir) / (split + '.csv')
    reference_names = REFERENCES if split != 'test' else ('ground truth',)
    required = {'Patch filename', *MARKERS, *reference_names}
    records, missing, seen = [], [], set()
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Missing CG columns in %s: %s' %
                             (path, sorted(required - set(reader.fieldnames or []))))
        for line, row in enumerate(reader, 2):
            if None in row or any(v is None for v in row.values()):
                raise ValueError('%s:%d: malformed CSV row' % (path, line))
            patch = row['Patch filename'].strip()
            if not patch or '/' in patch or '\\' in patch or patch in ('.', '..'):
                raise ValueError('%s:%d: invalid patch filename %r' % (path, line, patch))
            filename = patch if patch.lower().endswith('.jpg') else patch + '.jpg'
            patch_id = filename[:-4]
            if patch_id in seen:
                raise ValueError('%s:%d: duplicate patch %s' % (path, line, patch_id))
            seen.add(patch_id)
            image_path = Path(image_root) / split / filename
            if check_files and not image_path.is_file():
                missing.append(str(image_path))
            votes = [_integer_label(row[m], {-1, 0, 1, 2, 3}, path, line, m) for m in MARKERS]
            references = {name: _integer_label(row[name], {0, 1, 2, 3}, path, line, name)
                          for name in reference_names}
            if split == 'train' and all(v == -1 for v in votes):
                raise ValueError('%s:%d: training patch has no valid marker annotation' % (path, line))
            records.append(dict(patch_id=patch_id, image_path=str(image_path),
                                votes=votes, references=references))
    if not records:
        raise ValueError('Empty CG split: %s' % path)
    if missing:
        raise FileNotFoundError('CG %s: %d/%d images missing; first paths: %s. '
                                'Set --cg-root to the directory containing train/val/test.' %
                                (split, len(missing), len(records), missing[:5]))
    return records


class CrowdGleason(Dataset):
    def __init__(self, records, split, transform=None, seed=1041):
        self.mode = split
        self.transform = transform
        self.num_classes = 4
        self.unique_patch_count = len(records)
        self.paths, self.patch_ids, self.sample_ids, labels = [], [], [], []
        self.partitions = {}
        references = {name: [] for name in (REFERENCES if split != 'test' else ('ground_truth',))}
        if split == 'train':
            # Assign each image exactly once, only to a marker who actually labeled it.
            # Fewest eligible markers first; then choose the least-loaded eligible client.
            # Fixed-seed random ties do not use pathology labels or reference labels.
            self.cg_assignment_seed = int(seed)
            rng = random.Random(self.cg_assignment_seed)
            ordered = sorted(records, key=lambda item: item['patch_id'])
            rng.shuffle(ordered)
            ordered.sort(key=lambda item: sum(v != -1 for v in item['votes']))
            owners, client_sizes = {}, [0] * len(MARKERS)
            for record in ordered:
                eligible = [i for i, vote in enumerate(record['votes']) if vote != -1]
                if not eligible:
                    raise ValueError('CG training patch has no valid marker: ' + record['patch_id'])
                if record['patch_id'] in owners:
                    raise ValueError('Duplicate CG training patch: ' + record['patch_id'])
                smallest = min(client_sizes[i] for i in eligible)
                client = rng.choice([i for i in eligible if client_sizes[i] == smallest])
                owners[record['patch_id']] = client
                client_sizes[client] += 1
            for client, marker in enumerate(MARKERS):
                indices = []
                for record in records:
                    if owners[record['patch_id']] != client:
                        continue
                    label = record['votes'][client]
                    if label == -1:
                        raise AssertionError('CG assigned a patch to a marker without a valid annotation')
                    indices.append(len(labels))
                    labels.append(label)
                    self.paths.append(record['image_path'])
                    self.patch_ids.append(record['patch_id'])
                    self.sample_ids.append(marker + ':' + record['patch_id'])
                    for name in REFERENCES:
                        references[name].append(record['references'][name])
                if not indices:
                    raise ValueError('CG %s has no training annotations' % marker)
                self.partitions[client] = indices
            if len(labels) != len(records) or len(set(self.patch_ids)) != len(records):
                raise AssertionError('CG train allocation must use every patch exactly once')
        else:
            for record in records:
                labels.append(record['references']['MV' if split == 'val' else 'ground truth'])
                self.paths.append(record['image_path'])
                self.patch_ids.append(record['patch_id'])
                self.sample_ids.append(record['patch_id'])
                for name in references:
                    references[name].append(record['references']['ground truth' if name == 'ground_truth' else name])
        self.labels = np.asarray(labels, dtype=np.int64)
        self.targets = np.eye(4, dtype=np.float32)[self.labels]
        self.cg_reference_labels = {key: np.asarray(value, dtype=np.int64)
                                    for key, value in references.items()}
        # A read-only diagnostic reference; losses use targets (marker annotations).
        self.real_labels = self.cg_reference_labels['ground_truth' if split == 'test' else 'MV'].copy()

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        with Image.open(self.paths[index]) as source:
            image = source.convert('RGB')
        if self.transform is not None:
            image = self.transform(image)
        # Read targets at access time so existing label-correction methods still work.
        return {'image': image, 'target': self.targets[index], 'index': index}


def build_crowdgleason(args):
    from torchvision import transforms
    label_dir = getattr(args, 'cg_label_dir', None) or str(Path(__file__).parent / 'cg_labels')
    image_root = getattr(args, 'cg_root', './legacy_data/CrowdGleason')
    records = {split: read_cg_split(label_dir, image_root, split) for split in ('train', 'val', 'test')}
    ids = {split: {row['patch_id'] for row in rows} for split, rows in records.items()}
    for left, right in (('train', 'val'), ('train', 'test'), ('val', 'test')):
        overlap = ids[left] & ids[right]
        if overlap:
            raise ValueError('CG patch overlap between %s and %s: %s' % (left, right, sorted(overlap)[:5]))
    normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    train_transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
        transforms.RandomHorizontalFlip(), transforms.ToTensor(), normalize])
    eval_transform = transforms.Compose([transforms.Resize((224, 224)), transforms.ToTensor(), normalize])
    train = CrowdGleason(records['train'], 'train', train_transform, seed=args.seed)
    valid = CrowdGleason(records['val'], 'val', eval_transform)
    test = CrowdGleason(records['test'], 'test', eval_transform)
    args.n_clients = args.num_users = 7
    args.n_classes, args.input_channel = 4, 3
    logging.info('CG: 7 marker clients; %d unique train patches -> %d disjoint training records; '
                 'val=%d test=%d; no synthetic noise, IID/Dirichlet splitting disabled.',
                 train.unique_patch_count, len(train), len(valid), len(test))
    logging.info('CG balanced disjoint allocation seed=%d: each patch belongs to exactly one eligible marker; '
                 'client sizes=%s; training labels stay marker-specific. '
                 'Validation selection uses the equal mean of MV/DS/GLAD/MACE Macro-F1.',
                 train.cg_assignment_seed, [len(train.partitions[i]) for i in range(7)])
    return train, valid, test, train.partitions


def initialize_cg_annotations(args, dataset, dict_users, output_dir):
    """Legacy 5-tuple adapter. Report reference disagreement; do NOT perturb labels.

    Noise rate = disagreeing annotations / annotations of this marker.
    Mean noise distance = absolute grade distance averaged ONLY over disagreements.
    The zero-disagreement distance is undefined (NaN), not an estimated zero.
    MV is used only for the existing per-round read-only RSS/client diagnostics.
    """
    observed = np.asarray(dataset.labels, dtype=np.int64)
    rows, rates, distances = [], np.zeros(7), np.zeros(7)
    for client in range(7):
        indices = np.asarray(dict_users[client], dtype=np.int64)
        for reference in REFERENCES:
            reference_labels = dataset.cg_reference_labels[reference][indices]
            absolute = np.abs(observed[indices] - reference_labels)
            changed = absolute > 0
            distance = float(absolute[changed].mean()) if changed.any() else float('nan')
            row = dict(client=client, marker=MARKERS[client], reference=reference,
                       n_samples=len(indices), n_disagree=int(changed.sum()),
                       noise_rate=float(changed.mean()), mean_noise_distance=distance)
            rows.append(row)
            logging.info('CG client=%d (%s) reference=%s n=%d disagree=%d '
                         'noise_rate=%.4f%% mean_noise_distance=%.6f (disagreements only)',
                         client, MARKERS[client], reference, len(indices), int(changed.sum()),
                         100 * row['noise_rate'], distance)
            if reference == 'MV':
                rates[client], distances[client] = row['noise_rate'], distance
    if output_dir is not None:
        output_path = Path(output_dir) / 'cg_client_reference_noise.csv'
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with output_path.open('w', encoding='utf-8-sig', newline='') as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    changed = observed != dataset.cg_reference_labels['MV']
    groups = [np.flatnonzero(rates == 0).tolist(), [], []]
    return (np.eye(4, dtype=np.float32)[observed], groups,
            np.flatnonzero(changed).tolist(), rates, distances)
