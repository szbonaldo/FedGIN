"""LIDC reader-derived references, matched to existing split membership.

The CSV's precomputed malignancy column is not the reference for nodule rows.
Stable keyed tie draws keep labels independent of CSV order, method and workers.
"""
import ast
from collections import Counter
import csv
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import re

import numpy as np


def stable_choice(candidates, seed, key, purpose):
    """Uniform draw over the supplied entries (duplicate readers retain weight)."""
    candidates = tuple(candidates)
    if not candidates:
        raise ValueError('Cannot select from an empty candidate list')
    digest = hashlib.sha256(f'{int(seed)}|{purpose}|{key}'.encode('utf-8')).digest()
    return random.Random(int.from_bytes(digest, 'big')).choice(candidates)


def patient_key(value):
    value = str(value).strip()
    if value.startswith('LIDC-IDRI-'):
        value = value[len('LIDC-IDRI-'):]
    try:
        number = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f'LIDC patient_id must be a positive integer: {value!r}') from exc
    if not math.isfinite(number) or number < 1 or number != int(number):
        raise ValueError(f'LIDC patient_id must be a positive integer: {value!r}')
    return f'LIDC-IDRI-{int(number):04d}'


def image_key(value):
    value = str(value).strip().replace('\\', '/').rsplit('/', 1)[-1]
    if value.endswith('.npy'):
        value = value[:-4]
    if not value or value.lower() in {'none', 'nan'}:
        raise ValueError('LIDC original_image must not be missing')
    return value


def row_key(row):
    return patient_key(row['patient_id']), image_key(row['original_image'])


def reader_ratings(value):
    """Keep valid reader scores; explicit missing entries do not cast votes."""
    if isinstance(value, str):
        try:
            value = ast.literal_eval(value)
        except (ValueError, SyntaxError) as exc:
            raise ValueError('list_of_malignancy must contain a literal list of reader scores') from exc
    if not isinstance(value, (list, tuple)):
        raise ValueError('list_of_malignancy must contain a list of reader scores')
    checked = []
    for score in value:
        if score is None or (isinstance(score, str) and score.strip().lower() in {'', 'nan', 'none', 'na'}):
            continue
        if isinstance(score, bool):
            raise ValueError('Boolean values are not LIDC reader grades')
        try:
            number = float(score)
        except (ValueError, TypeError) as exc:
            raise ValueError(f'Invalid LIDC reader score: {score!r}') from exc
        if math.isnan(number):
            continue
        if not math.isfinite(number) or number != int(number) or not 1 <= number <= 5:
            raise ValueError(f'LIDC reader grades must be integers in 1..5: {score!r}')
        checked.append(int(number))
    return tuple(checked)


def consensus_labels(ratings, seed, key):
    """Return mode-first reference, supported median reference, and raw median.

    Mode: highest count -> closest to full-score median -> seeded tie draw.
    Median: closest supported grade -> highest count -> seeded tie draw.
    Empty ratings are handled only after the caller has confirmed class 0.
    """
    ratings = tuple(ratings)
    if not ratings:
        return 0, 0, 0.
    counts = Counter(ratings)
    median = float(np.median(ratings))
    modes = sorted(k for k, n in counts.items() if n == max(counts.values()))
    distance = min(abs(k - median) for k in modes)
    modes = [k for k in modes if abs(k - median) == distance]
    majority = stable_choice(modes, seed, key, 'reference_tie')
    distance = min(abs(k - median) for k in counts)
    middle = sorted(k for k in counts if abs(k - median) == distance)
    support = max(counts[k] for k in middle)
    middle = [k for k in middle if counts[k] == support]
    # Share the tie draw: identical final candidate sets must not disagree just
    # because they were reached by two different reference-label rules.
    median_label = stable_choice(middle, seed, key, 'reference_tie')
    return majority, median_label, median


def _clean_row(row, ratings):
    clean_flag = str(row.get('is_clean', '')).strip().lower()
    if ratings:
        if clean_flag in {'true', '1'}:
            raise ValueError('A row marked is_clean has nonempty reader ratings')
        return False
    zero = str(row.get('malignancy', '')).strip() in {'0', '0.0'}
    if not (clean_flag in {'true', '1'} or zero):
        raise ValueError('No valid reader scores for a non-clean row; cannot invent its reference label')
    return True


def _group_key(row, patient, image, clean):
    nodule = str(row.get('nodule_no', '')).strip()
    if nodule and nodule.lower() not in {'nan', 'none'}:
        try:
            number = float(nodule)
            if not math.isfinite(number) or number < 0 or number != int(number):
                raise ValueError
            nodule = str(int(number))
        except ValueError as exc:
            raise ValueError(f'Invalid nodule_no: {nodule!r}') from exc
    else:
        match = re.search(r'_(NI\d+|CN\d+)(?:_|$)', image)
        nodule = match.group(1) if match else image
    return f'{patient}|{"clean" if clean else "nodule"}|{nodule}'


@dataclass(frozen=True)
class LidcReference:
    patient: str
    image: str
    group_id: str
    ratings: tuple
    majority: int
    median: int
    raw_median: float
    clean: bool
    row_number: int
    source_label: str


def load_metadata(path, seed):
    """Parse the master metadata once; exact patient/image joins are mandatory."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f'LIDC master metadata missing: {path}; set --lidc-meta-csv')
    result, groups = {}, {}
    with path.open('r', encoding='utf-8-sig', newline='') as handle:
        reader = csv.DictReader(handle)
        required = {'patient_id', 'original_image', 'list_of_malignancy'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f'LIDC metadata missing columns {sorted(required - set(reader.fieldnames or []))}: {path}')
        for number, row in enumerate(reader, 2):
            try:
                if None in row or any(v is None for v in row.values()):
                    raise ValueError('CSV row width differs from its header')
                patient, image = row_key(row)
                ratings = reader_ratings(row['list_of_malignancy'])
                clean = _clean_row(row, ratings)
                group_id = _group_key(row, patient, image, clean)
                signature = tuple(sorted(ratings))
                if group_id in groups and groups[group_id] != signature:
                    raise ValueError(f'Conflicting reader scores across slices of {group_id}')
                groups[group_id] = signature
                majority, median, raw = consensus_labels(ratings, seed, group_id)
                reference = LidcReference(patient, image, group_id, ratings, majority, median, raw, clean, number,
                                          str(row.get('malignancy', '')))
                key = (patient, image)
                if key in result:
                    previous = result[key]
                    if (previous.group_id, tuple(sorted(previous.ratings)), previous.clean) != (group_id, signature, clean):
                        raise ValueError(f'Conflicting duplicate metadata key {key}; previous row {previous.row_number}')
                else:
                    result[key] = reference
            except (ValueError, KeyError, TypeError) as exc:
                raise ValueError(f'{path}: row {number}: {exc}') from exc
    if not result:
        raise ValueError(f'Empty LIDC metadata: {path}')
    return result


def add_reader_noise(args, dataset, partitions, output_dir):
    """Legacy EyePACS adapter: corrupt floor(0.27*N) training slices once.

    This uses the same sample ordering and RNG as FedGIN/lidc_noise.py.
    Eligible readers, including repeated grades, are sampled uniformly.
    """
    import logging
    rate = float(args.lidc_noise_rate)
    if not 0 <= rate <= 1:
        raise ValueError('--lidc-noise-rate must be within [0, 1]')
    clean = np.asarray(dataset.real_labels, dtype=np.int64)
    if dataset.mode != 'train' or not len(clean):
        raise ValueError('Reader noise requires a nonempty LIDC training split')
    ids = dataset.sample_ids
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate LIDC training sample IDs')
    candidates = [[int(y) for y in votes if int(y) != int(ref)]
                  for votes, ref in zip(dataset.lidc_reader_ratings, clean)]
    eligible = [i for i, values in enumerate(candidates) if values]
    count = int(rate * len(clean))
    if count > len(eligible):
        raise ValueError(f'LIDC requires {count}/{len(clean)} noisy slices but only '
                         f'{len(eligible)} have disagreeing reader votes; no labels were fabricated.')
    rng = random.Random(int(args.seed) + 101)
    selected = rng.sample(sorted(eligible, key=lambda i: ids[i]), count)
    observed = clean.copy()
    for i in sorted(selected, key=lambda i: ids[i]):
        observed[i] = rng.choice(candidates[i])
    changed = observed != clean
    client_rates = np.zeros(args.n_clients)
    client_distance = np.zeros(args.n_clients)
    for client, indices in partitions.items():
        ix = np.asarray(list(indices), dtype=np.int64)
        if len(ix):
            client_rates[client] = changed[ix].mean()
            altered = ix[changed[ix]]
            if len(altered):
                client_distance[client] = np.abs(observed[altered] - clean[altered]).mean()
        logging.info('LIDC reader noise client=%s: %d/%d (%.4f)', client,
                     int(changed[ix].sum()), len(ix), client_rates[client])
    logging.info('LIDC reader noise: %d/%d changed (%.6f), eligible=%d; seed=%d; validation/test unchanged',
                 count, len(clean), count / len(clean), len(eligible), int(args.seed))
    # No synthetic easy/hard client assignment: legacy API slots are unused by Fedtry2.
    groups = [np.flatnonzero(client_rates == 0).tolist(), [], []]
    return (np.eye(args.n_classes, dtype=np.float32)[observed], groups,
            np.flatnonzero(changed).tolist(), client_rates, client_distance)


def fiveclass_partitions(args, dataset, iid_sampling, non_iid_sampling):
    """Use a separate cache; preserve existing client ownership where available."""
    import logging
    directory = Path('non-iid-dictusers' if args.iid == 0 else 'iid-dictusers')
    directory.mkdir(parents=True, exist_ok=True)
    stem = f'{args.dataset}_{args.seed}_{args.n_clients}'
    if args.iid == 0:
        stem += f'_{args.alpha_dirichlet}'
    signature = '\n'.join(f'{old}:{sid}' for old, sid in zip(dataset.source_indices, dataset.sample_ids))
    digest = hashlib.sha256(signature.encode('utf-8')).hexdigest()[:12]
    cache = directory / f'{stem}_fiveclass_{digest}.npy'
    original_cache = directory / f'{stem}.npy'
    cached = cache.is_file()
    if cached:
        partitions = np.load(cache, allow_pickle=True).item()
    elif original_cache.is_file():
        original = np.load(original_cache, allow_pickle=True).item()
        all_old = [int(i) for indices in original.values() for i in indices]
        if (set(original) != set(range(args.n_clients)) or len(set(all_old)) != len(all_old)
                or any(i < 0 or i >= dataset.unfiltered_size for i in all_old)):
            raise ValueError(f'Existing client cache is incompatible with the original split: {original_cache}')
        remap = {int(old): new for new, old in enumerate(dataset.source_indices)}
        partitions = {k: [remap[int(i)] for i in original[k] if int(i) in remap]
                      for k in range(args.n_clients)}
        logging.info('LIDC five-class: retained existing nodule/client ownership from %s', original_cache)
    elif args.iid == 0:
        partitions = non_iid_sampling(dataset.labels, 5, 1.0, args.n_clients,
                                     seed=args.seed, alpha_dirichlet=args.alpha_dirichlet)
    else:
        partitions = iid_sampling(len(dataset), args.n_clients, args.seed)
    if set(partitions) != set(range(args.n_clients)):
        raise ValueError('Five-class client cache has incorrect client IDs')
    partitions = {k: list(map(int, partitions[k])) for k in range(args.n_clients)}
    indices = [i for values in partitions.values() for i in values]
    if len(set(indices)) != len(indices) or any(i < 0 or i >= len(dataset) for i in indices):
        raise ValueError(f'Invalid or overlapping five-class client indices: {cache}')
    missing = sorted(set(range(len(dataset))) - set(indices))
    if cached and missing:
        raise ValueError(f'Incomplete five-class client cache: {cache}')
    # The original IID sampler can leave a remainder; assign only those unowned samples.
    for index in missing:
        client = min(partitions, key=lambda k: (len(partitions[k]), k))
        partitions[client].append(index)
    if missing:
        logging.info('LIDC five-class: assigned %d previously unassigned samples', len(missing))
    empty = [k for k, values in partitions.items() if not values]
    if empty:
        raise ValueError(f'Clients {empty} have no nodule samples after filtering; reduce n_clients or supply a valid partition.')
    if not cached:
        np.save(cache, partitions, allow_pickle=True)
    logging.info('LIDC five-class client counts=%s; cache=%s',
                 [len(partitions[k]) for k in range(args.n_clients)], cache)
    return partitions
