"""Read-only Fedtry2 diagnostics: requested scalars/CM and four summary CSVs only.

Rates returned by this module are fractions (0..1); console rates use percent.
BACC/classwise MAE average the GT-present classes. Macro-F1 averages classes
present in either GT or predictions (standard sklearn macro-F1 convention).
Thus a perfect one-class subset has F1=1 instead of an artificial 1/C.
LIDC supports six classes including clean/background 0, or nodule-only five
classes with clinical grades 1..5 encoded internally as 0..4. Displayed classes
use the original grades. In six-class mode, clean 0 is not a malignancy grade;
in five-class mode, internal 0 is grade 1 and must never be treated as clean.
MAE/under/over/EMD use label-index distance, unchanged by the five-class offset.
ECE uses 15 equal-width confidence
bins; Brier is the multiclass sum of squared probability errors, not its /C mean.
RSS diagnostics use references only AFTER selection and cannot change its result.
"""

import logging
import csv
from collections import Counter
from pathlib import Path

import numpy as np


METRIC_FIELDS = [
    'run', 'round', 'split', 'reference', 'subset', 'n', 'acc', 'bacc',
    'macro_f1', 'mae', 'classwise_mae', 'qwk', 'under_rate', 'over_rate',
    'severe_under_rate', 'severe_over_rate', 'ece', 'brier', 'nll',
    'cross_entropy', 'kl', 'js', 'emd',
]
CM_FIELDS = ['run', 'round', 'split', 'reference', 'subset', 'n', 'true_class', 'predicted_class', 'count']
RSS_GROUP_FIELDS = ['run', 'round', 'client', 'group', 'count', 'removed', 'removal_rate']
RSS_CLASS_FIELDS = ['run', 'round', 'client', 'correct_class', 'count', 'removed', 'removal_rate']


def _append_rows(output_dir, filename, fieldnames, rows):
    """Append summary rows with a fixed schema; no prediction or feature artifacts."""
    if output_dir is None or not rows:
        return
    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    exists = path.exists() and path.stat().st_size > 0
    if exists:
        with path.open('r', encoding='utf-8-sig', newline='') as stream:
            if next(csv.reader(stream), None) != fieldnames:
                raise ValueError(f'Existing diagnostic CSV has an incompatible header: {path}')
    with path.open('a', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow({field: row.get(field, float('nan')) for field in fieldnames})


def _mean_or_nan(values):
    values = np.asarray(values, dtype=float)
    return float(values.mean()) if values.size else float('nan')


def client_lid(probabilities, k=20, chunk_size=256):
    """Mean valid local intrinsic dimension of prediction probabilities.

    As in the old lid_term, distances are Euclidean and the local MLE is
    -k_eff / sum(log(r_i/r_max)). Use up to 20 positive-distance neighbours;
    exclude self and exact duplicate vectors. A query with fewer than two
    neighbours or a degenerate/nonfinite denominator has no estimate. Return
    (NaN, 0) if none are estimable, never a synthetic zero. This diagnostic is
    computed on softmax vectors, not on hidden feature embeddings.
    """
    if probabilities is None:
        return float('nan'), 0
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if probabilities.ndim != 2:
        raise ValueError('client_lid expects an [N, C] probability array.')
    if int(k) != k or int(chunk_size) != chunk_size or k < 2 or chunk_size < 1:
        raise ValueError('client_lid requires integer k>=2 and chunk_size>=1.')
    values = probabilities[np.all(np.isfinite(probabilities), axis=1)]
    if len(values) < 3:
        return float('nan'), 0
    estimates = []
    for start in range(0, len(values), int(chunk_size)):
        query = values[start:start + int(chunk_size)]
        # Accumulate per dimension: bounded O(chunk*N) memory and exact zeros
        # for repeated vectors, without Gram-matrix cancellation near zero.
        squared = np.zeros((len(query), len(values)), dtype=np.float64)
        for dimension in range(values.shape[1]):
            delta = query[:, dimension, None] - values[None, :, dimension]
            squared += delta * delta
        for row, distances in enumerate(np.sqrt(squared)):
            distances[start + row] = 0.
            positive = distances[(distances > 0) & np.isfinite(distances)]
            effective_k = min(int(k), len(positive))
            if effective_k < 2:
                continue
            neighbours = np.partition(positive, effective_k - 1)[:effective_k]
            denominator = float(np.log(neighbours / neighbours.max()).sum())
            if not np.isfinite(denominator) or denominator >= -1e-12:
                continue
            estimate = -effective_k / denominator
            if np.isfinite(estimate) and estimate > 0:
                estimates.append(estimate)
    return _mean_or_nan(estimates), len(estimates)


def _ordinal_metrics(labels, predictions, n_classes):
    difference = predictions - labels
    return {
        'mae': _mean_or_nan(np.abs(difference)),
        'classwise_mae': _mean_or_nan([
            np.abs(difference[labels == category]).mean()
            for category in range(n_classes) if np.any(labels == category)
        ]),
        'under_rate': _mean_or_nan(difference < 0),
        'over_rate': _mean_or_nan(difference > 0),
        'severe_under_rate': _mean_or_nan(difference <= -2),
        'severe_over_rate': _mean_or_nan(difference >= 2),
    }


def metrics_from_probabilities(labels, probabilities, n_classes, lidc=False, fixed_class_f1=False):
    """Pure NumPy metric core, shared by evaluation and numerical regression tests."""
    labels = np.asarray(labels)
    probabilities = np.asarray(probabilities, dtype=np.float64)
    if labels.ndim != 1 or not np.all(np.isfinite(labels)):
        raise ValueError('Evaluation labels must be a finite one-dimensional array.')
    if np.any(labels != np.floor(labels)):
        raise ValueError('Evaluation labels must be integer class indices.')
    labels = labels.astype(np.int64)
    if n_classes < 2 or probabilities.shape != (len(labels), n_classes):
        raise ValueError('Expected evaluation probabilities of shape [N, n_classes].')
    if np.any((labels < 0) | (labels >= n_classes)):
        raise ValueError('Evaluation reference outside configured classes.')
    if not np.all(np.isfinite(probabilities)) or np.any(probabilities < 0):
        raise ValueError('Probabilities must be finite and nonnegative.')
    if len(labels) and not np.allclose(probabilities.sum(axis=1), 1., atol=1e-5):
        raise ValueError('Each probability row must sum to one.')
    predictions = probabilities.argmax(axis=1)
    cm = np.zeros((n_classes, n_classes), dtype=np.int64)
    np.add.at(cm, (labels, predictions), 1)
    support, predicted = cm.sum(axis=1), cm.sum(axis=0)
    correct = np.diag(cm).astype(float)
    recall = np.divide(correct, support, out=np.full(n_classes, np.nan), where=support > 0)
    f1 = np.divide(2 * correct, support + predicted,
                   out=np.zeros(n_classes), where=(support + predicted) > 0)
    metrics = {
        'n': int(len(labels)),
        'acc': float(correct.sum() / len(labels)) if len(labels) else float('nan'),
        'bacc': _mean_or_nan(recall[support > 0]),
        'macro_f1': _mean_or_nan(f1 if fixed_class_f1 else f1[(support + predicted) > 0]) if len(labels) else float('nan'),
        **_ordinal_metrics(labels, predictions, n_classes),
        'qwk': float('nan'), 'ece': float('nan'),
        'brier': float('nan'), 'nll': float('nan'),
    }
    if len(labels):
        distance = np.subtract.outer(np.arange(n_classes), np.arange(n_classes)) ** 2
        expected = np.outer(support, predicted) / len(labels)
        denominator = float((distance * expected).sum())
        if denominator > 0:
            metrics['qwk'] = 1. - float((distance * cm).sum()) / denominator
        confidence = probabilities.max(axis=1)
        bin_ids = np.minimum((confidence * 15).astype(np.int64), 14)
        accurate = labels == predictions
        metrics['ece'] = float(sum(
            np.mean(bin_ids == b) * abs(accurate[bin_ids == b].mean() - confidence[bin_ids == b].mean())
            for b in range(15) if np.any(bin_ids == b)
        ))
        one_hot = np.eye(n_classes, dtype=float)[labels]
        metrics['brier'] = float(((probabilities - one_hot) ** 2).sum(axis=1).mean())
        metrics['nll'] = float(-np.log(np.clip(probabilities[np.arange(len(labels)), labels], 1e-12, 1.)).mean())
    return metrics, cm


def distribution_metrics(reference, probabilities):
    """Compare reader-frequency q to predicted p; no hard accuracy/calibration.

    Natural logarithms are used. EMD is the sum over adjacent ordinal thresholds
    of |CDF_q-CDF_p|, with unit label-index spacing (0..C-1). Shifting five-class
    indices 0..4 to clinical grades 1..5 does not change this distance.
    """
    q, p = np.asarray(reference, dtype=np.float64), np.asarray(probabilities, dtype=np.float64)
    if q.ndim != 2 or q.shape != p.shape:
        raise ValueError('Reference and predicted distributions must both have shape [N, C].')
    if not np.all(np.isfinite(q)) or np.any(q < 0) or (len(q) and not np.allclose(q.sum(1), 1., atol=1e-5)):
        raise ValueError('Reader reference must be a finite probability distribution.')
    if not np.all(np.isfinite(p)) or np.any(p < 0) or (len(p) and not np.allclose(p.sum(1), 1., atol=1e-5)):
        raise ValueError('Prediction must be a finite probability distribution.')
    result = dict(n=int(len(q)), cross_entropy=float('nan'), kl=float('nan'),
                  js=float('nan'), brier=float('nan'), emd=float('nan'))
    if not len(q):
        return result
    log_q, log_p = np.log(np.clip(q, 1e-12, 1.)), np.log(np.clip(p, 1e-12, 1.))
    midpoint = .5 * (q + p)
    log_midpoint = np.log(np.clip(midpoint, 1e-12, 1.))
    result.update(
        cross_entropy=float(-(q * log_p).sum(1).mean()),
        kl=float((q * (log_q - log_p)).sum(1).mean()),
        js=float((.5 * (q * (log_q - log_midpoint)).sum(1)
                  + .5 * (p * (log_p - log_midpoint)).sum(1)).mean()),
        brier=float(((q - p) ** 2).sum(1).mean()),
        emd=float(np.abs(q.cumsum(1)[:, :-1] - p.cumsum(1)[:, :-1]).sum(1).mean()),
    )
    return result


def _reader_arrays(dataset, reference):
    """Return valid-reader counts and maximum vote support, or None if unavailable."""
    ratings = None
    for name in ('lidc_reader_ratings', 'list_of_malignancy', 'ratings'):
        if getattr(dataset, name, None) is not None:
            ratings = getattr(dataset, name)
            break
    if ratings is not None:
        if len(ratings) != len(reference):
            raise ValueError('Reader ratings and evaluation samples are not aligned.')
        counts = np.asarray([len(values) for values in ratings], dtype=np.int64)
        support = np.asarray([max(Counter(values).values(), default=0) for values in ratings], dtype=np.int64)
        return counts, support
    counts = getattr(dataset, 'lidc_reader_counts', None)
    q = getattr(dataset, 'lidc_reference_probabilities', None)
    if counts is None or q is None:
        return None
    counts, q = np.asarray(counts), np.asarray(q)
    if counts.shape != (len(reference),) or q.ndim != 2 or len(q) != len(reference):
        raise ValueError('LIDC reader counts/distributions are not aligned with evaluation data.')
    return counts, np.rint(q.max(1) * counts).astype(np.int64)


def _nodule_mask(dataset, reference):
    """Keep internal class 0 as grade 1 in nodule-only five-class mode."""
    clean = getattr(dataset, 'benign_flag', None)
    if clean is not None:
        clean = np.asarray(clean, dtype=bool)
        if clean.shape != (len(reference),):
            raise ValueError('LIDC clean flags and reference labels are not aligned.')
        return ~clean
    if int(getattr(dataset, 'lidc_label_offset', 0)) == 1:
        return np.ones(len(reference), dtype=bool)
    return np.asarray(reference) != 0


def _evaluation_subsets(dataset, primary_reference):
    all_samples = np.ones(len(primary_reference), dtype=bool)
    groups = {'all': all_samples}
    arrays = _reader_arrays(dataset, primary_reference)
    if arrays is None:
        return groups
    counts, support = arrays
    nodule = _nodule_mask(dataset, primary_reference)
    eligible = nodule & (counts >= 2)
    groups.update(
        high=eligible & (support >= 3),
        low=eligible & (support <= 2),
        single_reader=nodule & (counts == 1),
    )
    if int(getattr(dataset, 'lidc_label_offset', 0)) == 0:
        groups['clean0'] = ~nodule
    # A non-clean case with no valid votes cannot receive an invented reader group.
    if np.any(nodule & (counts == 0)):
        groups['reader_unavailable'] = nodule & (counts == 0)
    return groups


def _metric_row(metrics, run, round, split, reference, subset):
    row = dict(run=run, round=round, split=split, reference=reference, subset=subset)
    row.update(metrics)
    return row


def _batch_images(batch):
    if isinstance(batch, dict):
        for key in ('image', 'images', 'input', 'image_aug_1'):
            if key in batch:
                return batch[key]
        raise KeyError('Evaluation batch does not contain an image tensor.')
    if isinstance(batch, (tuple, list)):
        if len(batch) == 2:  # (image, label)
            return batch[0]
        if len(batch) == 3:  # (original_index, image, label)
            return batch[1]
    raise ValueError('Expected a dict, (image, label), or (index, image, label) batch.')


def _label_array(dataset):
    labels = getattr(dataset, 'labels', None)
    if labels is None:
        labels = getattr(dataset, 'targets', None)
    if labels is None:
        raise ValueError('Evaluation dataset must expose labels or targets in dataset order.')
    if hasattr(labels, 'detach'):
        labels = labels.detach().cpu().numpy()
    labels = np.asarray(labels)
    return labels.argmax(axis=1) if labels.ndim == 2 else labels


def _log_metrics(prefix, metrics):
    logging.info(
        '%s n=%d ACC=%.3f%% BACC=%.3f%% Macro-F1=%.3f%% MAE=%.6f '
        'classwise-MAE=%.6f QWK=%.6f Under=%.3f%% Over=%.3f%% '
        'Severe-Under=%.3f%% Severe-Over=%.3f%% ECE15=%.6f Brier=%.6f NLL=%.6f',
        prefix, metrics['n'], 100 * metrics['acc'], 100 * metrics['bacc'],
        100 * metrics['macro_f1'], metrics['mae'], metrics['classwise_mae'],
        metrics['qwk'], 100 * metrics['under_rate'], 100 * metrics['over_rate'],
        100 * metrics['severe_under_rate'], 100 * metrics['severe_over_rate'],
        metrics['ece'], metrics['brier'], metrics['nll'])


def evaluate_round(net, dataset, args, round, run, output_dir=None, split='test',
                   return_predictions=False):
    """Log/save requested summaries; return primary-majority-all (metrics, CM).

    LIDC test: majority/median hard references and reader-distribution soft reference,
    each on all/high/low/single-reader subsets (plus clean0 in six-class mode).
    Validation uses only primary
    majority/all, so extra diagnostics cannot influence existing model selection.
    CG validation evaluates MV/DS/GLAD/MACE in one pass; selection_f1 is their
    equally weighted four-class macro-F1. CG test uses the supplied ground truth.
    Other datasets use ground_truth/all. No predictions/features/protocol file.
    return_predictions returns an in-memory array, never a prediction CSV.
    """
    import torch
    from torch.utils.data import DataLoader

    labels = _label_array(dataset)
    classes = int(args.n_classes)
    lidc = str(getattr(args, 'dataset', '')).lower() in ('lidc', 'lidc-idri', 'lidc_idri')
    cg = str(getattr(args, 'dataset', '')).lower() in ('cg', 'crowdgleason')
    label_offset = int(getattr(dataset, 'lidc_label_offset', 0)) if lidc else 0
    display_classes = list(range(label_offset, classes + label_offset))
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False,
                        num_workers=int(getattr(args, 'workers', 4)), drop_last=False)
    previous_training = bool(net.training)
    probabilities = []
    try:
        net.eval()
        with torch.no_grad():
            for batch in loader:
                images = _batch_images(batch).to(args.device)
                output = net(images)
                if isinstance(output, dict):
                    logits = output['logits']
                elif isinstance(output, (tuple, list)):
                    logits = output[1]  # Existing EyePACS ResNet: (feature, logits).
                else:
                    logits = output
                if logits.ndim != 2 or logits.shape[1] != classes:
                    raise ValueError('Model classifier output does not match args.n_classes.')
                probabilities.append(torch.softmax(logits.float(), dim=1).detach().cpu().numpy())
    finally:
        net.train(previous_training)
    probabilities = np.concatenate(probabilities) if probabilities else np.empty((0, classes))
    prefix = f"{getattr(args, 'exp', 'Fedtry2')} {split} run={run} round={round}"
    logging.info('%s Macro-F1 averages %s; '
                 'BACC/classwise-MAE average GT-present classes; error rates are percentages; '
                 'displayed classes=%s', prefix,
                 'all four classes (undefined class F1=0)' if cg else 'GT/prediction-present classes',
                 display_classes)
    if label_offset:
        logging.info('%s internal labels 0..4 map to clinical grades 1..5; no clean class', prefix)
    references = getattr(dataset, 'lidc_reference_labels', {}) if lidc else {}
    primary = np.asarray(references.get('majority', labels))
    primary_name = 'majority' if lidc else 'ground_truth'
    hard_references = {primary_name: primary}
    cg_validation = cg and (str(split).lower().startswith('validation') or str(split).lower() in ('valid', 'val'))
    if cg_validation:
        references = getattr(dataset, 'cg_reference_labels', {})
        required = ('MV', 'DS', 'GLAD', 'MACE')
        if set(references) != set(required):
            raise ValueError('CG validation requires MV, DS, GLAD, and MACE reference labels.')
        hard_references = {name: np.asarray(references[name]) for name in required}
        primary_name, primary = 'MV', hard_references['MV']
    full_test = lidc and str(split).lower().startswith('test')
    groups = _evaluation_subsets(dataset, primary) if full_test else {'all': np.ones(len(labels), dtype=bool)}
    if full_test and 'median' in references:
        hard_references['median'] = np.asarray(references['median'])
    if full_test:
        logging.info('%s reader groups: high=max votes>=3; low=max votes<=2; '
                     'both require >=2 readers; single-reader reported separately%s', prefix,
                     '; clean0 also separate' if label_offset == 0 else '')
    rows, confusion_rows = [], []
    primary_metrics, primary_cm = None, None
    reference_metrics = []
    for reference_name, reference in hard_references.items():
        if reference.shape != (len(labels),):
            raise ValueError('Evaluation hard reference and samples are not aligned.')
        for subset_name, mask in groups.items():
            metrics, cm = metrics_from_probabilities(reference[mask], probabilities[mask], classes,
                                                     lidc=lidc, fixed_class_f1=cg)
            if cg_validation and subset_name == 'all':
                reference_metrics.append(metrics)
            if reference_name == primary_name and subset_name == 'all':
                primary_metrics, primary_cm = metrics, cm
            tag = f'{prefix} reference={reference_name} subset={subset_name}'
            _log_metrics(tag, metrics)
            logging.info('%s confusion_matrix rows=GT columns=prediction classes=%s\n%s',
                         tag, display_classes, np.array2string(cm, max_line_width=200))
            rows.append(_metric_row(metrics, run, round, split, reference_name, subset_name))
            for actual in range(classes):
                for predicted in range(classes):
                    confusion_rows.append(dict(run=run, round=round, split=split,
                                               reference=reference_name, subset=subset_name, n=metrics['n'],
                                               true_class=actual + label_offset, predicted_class=predicted + label_offset,
                                               count=int(cm[actual, predicted])))
    soft_reference = getattr(dataset, 'lidc_reference_probabilities', None) if full_test else None
    if soft_reference is not None:
        soft_reference = np.asarray(soft_reference)
        if soft_reference.shape != probabilities.shape:
            raise ValueError('LIDC reader distribution does not match prediction shape.')
        for subset_name, mask in groups.items():
            metrics = distribution_metrics(soft_reference[mask], probabilities[mask])
            logging.info('%s reference=reader_distribution subset=%s n=%d '
                         'CrossEntropy=%.6f KL(q||p)=%.6f JS=%.6f Brier=%.6f EMD=%.6f',
                         prefix, subset_name, metrics['n'], metrics['cross_entropy'],
                         metrics['kl'], metrics['js'], metrics['brier'], metrics['emd'])
            rows.append(_metric_row(metrics, run, round, split, 'reader_distribution', subset_name))
    if cg_validation:
        # Each reference gets equal weight; never select against test ground truth.
        averaged = {key: (value if key == 'n' else float(np.mean([m[key] for m in reference_metrics])))
                    for key, value in reference_metrics[0].items()}
        _log_metrics(f'{prefix} reference=reference_mean subset=all', averaged)
        rows.append(_metric_row(averaged, run, round, split, 'reference_mean', 'all'))
        primary_metrics = dict(primary_metrics, selection_f1=averaged['macro_f1'])
    _append_rows(output_dir, 'metrics_rounds.csv', METRIC_FIELDS, rows)
    _append_rows(output_dir, 'confusion_long.csv', CM_FIELDS, confusion_rows)
    if return_predictions:
        return primary_metrics, primary_cm, probabilities.argmax(axis=1)
    return primary_metrics, primary_cm


def _selection_group(mask, removed):
    count = int(mask.sum())
    removed_count = int((mask & removed).sum())
    return {'count': count, 'removed': removed_count,
            'removal_rate': removed_count / count if count else float('nan')}


def _save_rss_summary(result, output_dir, run, round, client):
    rows = [dict(run=run, round=round, client=client, group='all', **result['total'])]
    rows.extend(dict(run=run, round=round, client=client, group=name, **group)
                for name, group in result['groups'].items())
    class_rows = [dict(run=run, round=round, client=client, correct_class=category, **group)
                  for category, group in result['correct_per_class'].items()]
    _append_rows(output_dir, 'rss_groups.csv', RSS_GROUP_FIELDS, rows)
    _append_rows(output_dir, 'rss_correct_classes.csv', RSS_CLASS_FIELDS, class_rows)


def report_rss(args, dataset, local_indices, retained_indices, round, run, client,
               output_dir=None, clean_labels=None):
    """Read-only selection audit; unknown/empty groups have rate NaN, never zero.

    LIDC hard/easy means consensus-label support <=2 / >=3 reader votes. This
    counts votes for the majority reference, NOT votes for the corrupted label.
    Clean samples are separate in six-class mode. Five-class internal class 0
    means clinical grade 1; class-specific summaries display original grades.
    Other datasets can pass clean_labels for correctness diagnostics; they do not
    acquire synthetic reader-support groups. Inputs must use original dataset IDs.
    """
    prefix = f"{getattr(args, 'exp', 'Fedtry2')} RSS run={run} round={round} client={client}"
    local = np.asarray(list(local_indices), dtype=np.int64).reshape(-1)
    retained = np.asarray(list(retained_indices), dtype=np.int64).reshape(-1)
    if len(np.unique(local)) != len(local) or len(np.unique(retained)) != len(retained):
        raise ValueError('RSS audit indices must not contain duplicates.')
    if not np.all(np.isin(retained, local)):
        raise ValueError('RSS retained indices must be a subset of this client.')
    observed_all = _label_array(dataset)
    if np.any((local < 0) | (local >= len(observed_all))):
        raise IndexError('RSS audit sample ID outside dataset.')
    reference = clean_labels if clean_labels is not None else getattr(dataset, 'real_labels', None)
    removed = ~np.isin(local, retained)
    result = {'total': _selection_group(np.ones(len(local), dtype=bool), removed),
              'groups': {}, 'correct_per_class': {}}
    if reference is None:
        result['status'] = 'clean_reference_unavailable'
        logging.info('%s total=%d removed=%d; clean reference absent, correctness/reader audit skipped',
                     prefix, len(local), int(removed.sum()))
        _save_rss_summary(result, output_dir, run, round, client)
        return result
    if hasattr(reference, 'detach'):
        reference = reference.detach().cpu().numpy()
    reference = np.asarray(reference)
    if reference.ndim != 1 or len(reference) != len(observed_all):
        raise ValueError('RSS clean reference must be aligned with the original dataset.')
    truth, observed = reference[local], observed_all[local]
    correct = observed == truth
    result['status'] = 'ok'
    for name, mask in (('correct_all', correct), ('incorrect_all', ~correct)):
        result['groups'][name] = _selection_group(mask, removed)
    lidc = str(getattr(args, 'dataset', '')).lower() in ('lidc', 'lidc-idri', 'lidc_idri')
    label_offset = int(getattr(dataset, 'lidc_label_offset', 0)) if lidc else 0
    for category in range(int(args.n_classes)):
        result['correct_per_class'][category + label_offset] = _selection_group(correct & (truth == category), removed)
    ratings = None
    if lidc:
        for name in ('lidc_reader_ratings', 'list_of_malignancy', 'ratings'):
            if getattr(dataset, name, None) is not None:
                ratings = getattr(dataset, name)
                break
    if ratings is not None:
        if len(ratings) != len(reference):
            raise ValueError('RSS reader ratings must be aligned with the original dataset.')
        nodule = _nodule_mask(dataset, reference)[local]
        support = np.zeros(len(local), dtype=np.int64)
        for position, sample_id in enumerate(local):
            if nodule[position]:
                support[position] = Counter(ratings[int(sample_id)])[int(truth[position])]
        hard = nodule & (support >= 1) & (support <= 2)
        easy = nodule & (support >= 3)
        reader_groups = [
            ('correct_hard', correct & hard), ('correct_easy', correct & easy),
            ('incorrect_hard', ~correct & hard), ('incorrect_easy', ~correct & easy),
        ]
        if label_offset == 0:
            reader_groups.append(('clean0_reader_support_NA', ~nodule))
        reader_groups.append(('nodule_reader_support_unavailable', nodule & (support == 0)))
        for name, mask in reader_groups:
            result['groups'][name] = _selection_group(mask, removed)
    else:
        result['reader_groups_status'] = 'unavailable_or_not_lidc'
        logging.info('%s reader-support grouping skipped (no LIDC reader ratings)', prefix)
    logging.info('%s all count=%d removed=%d removal=%.3f%%', prefix,
                 result['total']['count'], result['total']['removed'],
                 100 * result['total']['removal_rate'])
    for name, group in result['groups'].items():
        logging.info('%s group=%s count=%d removed=%d removal=%.3f%%', prefix, name,
                     group['count'], group['removed'], 100 * group['removal_rate'])
    for category, group in result['correct_per_class'].items():
        logging.info('%s correct_class=%d count=%d removed=%d removal=%.3f%%', prefix,
                     category, group['count'], group['removed'], 100 * group['removal_rate'])
    _save_rss_summary(result, output_dir, run, round, client)
    return result
