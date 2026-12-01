import logging
import random
from copy import deepcopy

import numpy as np
import torch

from model.build_model import build_model
from utils.local_training_init_corr import LocalUpdate


def add_likelyhood_noise(args, dict_users, dataset_train_target, writer, dataset_train):
    generate_epoch = 10  # local epochs
    real_noise_rate = [0.3, 0.3]    # random/ordinal
    noise_float_range = [0.5, 0.5]  # random/ordinal
    temperature = [5, 0.1]  # random/ordinal
    t_float_range = [50, 5]  # random/ordinal
    count = [0, 0]  # random/ordinal

    noise_client = 10
    p_high_level_noise_client = 0.3  # aptos:0.5/adience:0.6
    p_low_level_noise_client = 1-p_high_level_noise_client

    type_client = np.random.choice([0, 1], size=noise_client, p=[p_low_level_noise_client, p_high_level_noise_client])  # ordi:1,random:0
    clinum = [noise_client - np.count_nonzero(type_client), np.count_nonzero(type_client)]  # random/ordinal
    logging.info(f'hard_clients_num:{clinum[1]}, easy_clients_num:{clinum[0]}')
    low_noise_client = []

    user_id = list(range(args.n_clients))
    noise_user_id = random.sample(user_id, noise_client)
    trainer_locals = []
    netglob = build_model(args)
    noisy_idx = []

    clients_noise_rate = [0] * args.n_clients
    clients_ordinal_level = [0] * args.n_clients
    for i in user_id:
        trainer_locals.append(LocalUpdate(
            args, i, dataset_train, dict_users[i]))
    for j, idx in enumerate(noise_user_id):  # training over the subset
        local = trainer_locals[idx]
        temperature_client = random.uniform(temperature[type_client[j]], t_float_range[type_client[j]])
        noise_rate_client = random.uniform(real_noise_rate[type_client[j]], noise_float_range[type_client[j]])
        count[type_client[j]] += 1
        if type_client[j] == 0:
            low_noise_client.append(idx)
        dataset_train_target, noisy_sample_idx, ordinal_level = local.train_IDN_noise(net=deepcopy(netglob).to(args.device), writer=writer, generate_epoch=generate_epoch,
                          args=args, real_noise_rate=noise_rate_client, dataset_train=dataset_train_target, temperature=temperature_client, global_model=True, name='true')
        logging.info(f'client{idx}:type{type_client[j]},T:{temperature_client},Noise_rate:{noise_rate_client},Ordinal_level:{ordinal_level}')
        clients_noise_rate[idx] = noise_rate_client
        clients_ordinal_level[idx] = ordinal_level
        noisy_idx.extend(noisy_sample_idx)
    real_clean_noise_set = [set(user_id) - set(noise_user_id), set(low_noise_client), set(noise_user_id)-set(low_noise_client)]   # clean/random/ordinal
    return noise_user_id, dataset_train_target, real_clean_noise_set, noisy_idx, clients_noise_rate, clients_ordinal_level


def add_likelyhood_noise_v2(args, dict_users, dataset_train_target, writer, dataset_train):
    noise_rate_range = [[0.3, 0.4], [0.3, 0.4]]
    ordinal_range = [[0.5, 2], [7, 10]]
    p_ordinal = 0.5
    user_id = list(range(args.n_clients))
    noisy_idx = []
    clients_noise_rate = [0] * args.n_clients
    clients_ordinal_level = [0] * args.n_clients
    trainer_locals = []
    hard_list = []
    easy_list = []

    for i in user_id:
        trainer_locals.append(LocalUpdate(
            args, i, dataset_train, dict_users[i]))
    for j, idx in enumerate(user_id):
        local = trainer_locals[idx]
        # if idx in [1, 3, 4, 6, 8, 9, 10, 12, 13, 15, 17]:  # limuc
        if idx in [1, 2, 4, 5, 7, 8, 9, 11, 14, 15, 17, 18]:  # knee
        # if idx in [1, 5, 7, 9, 10, 11, 14, 17, 18, 19]:  # ISUP
            tp = 1
        else:
            tp = 0
        # tp = 0 if random.random() < p_ordinal else 1
        if tp:
            easy_list.append(idx)
        else:
            hard_list.append(idx)
        # ordinal_client = random.uniform(ordinal_range[tp][0], ordinal_range[tp][1])
        # noise_rate_client = random.uniform(noise_rate_range[tp][0], noise_rate_range[tp][1])
        ordinal_client = 100
        noise_rate_client = 0.2
        dataset_train_target, noisy_sample_idx, ordinal_level = local.new_ordinal_noise(real_noise_rate=noise_rate_client, dataset_train=dataset_train_target, std=ordinal_client)
        logging.info(f'client{idx}:std:{ordinal_client},Noise_rate:{noise_rate_client},Ordinal_level:{ordinal_level}')
        clients_noise_rate[idx] = noise_rate_client
        clients_ordinal_level[idx] = ordinal_level
        noisy_idx.extend(noisy_sample_idx.tolist())
    real_clean_noise_set = [[], np.array(easy_list), np.array(hard_list)]  # clean/random/ordinal
    return dataset_train_target, real_clean_noise_set, noisy_idx, clients_noise_rate, clients_ordinal_level

def add_likelyhood_noise_aaai(args, dict_users, dataset_train_target, writer, dataset_train):
    noise_rate_range = [[0.3, 0.4], [0.3, 0.4]]
    ordinal_range = [[0.5, 2], [7, 10]]
    p_ordinal = 0.5
    user_id = list(range(args.n_clients))
    noisy_idx = []
    clients_noise_rate = [0] * args.n_clients
    clients_ordinal_level = [0] * args.n_clients
    trainer_locals = []
    hard_list = []
    easy_list = []
    netglob = build_model(args)
    for i in user_id:
        trainer_locals.append(LocalUpdate(
            args, i, dataset_train, dict_users[i]))
    for j, idx in enumerate(user_id):
        local = trainer_locals[idx]
        # if idx in [1, 3, 4, 6, 8, 9, 10, 12, 13, 15, 17]:  # limuc
        if idx in [1, 2, 4, 5, 7, 8, 9, 11, 14, 15, 17, 18]:  # knee
        # if idx in [1, 5, 7, 9, 10, 11, 14, 17, 18, 19]:  # ISUP
            tp = 1
        else:
            tp = 0
        # tp = 0 if random.random() < p_ordinal else 1
        if tp:
            easy_list.append(idx)
        else:
            hard_list.append(idx)
        # ordinal_client = random.uniform(ordinal_range[tp][0], ordinal_range[tp][1])
        # noise_rate_client = random.uniform(noise_rate_range[tp][0], noise_rate_range[tp][1])
        ordinal_client = random.uniform(ordinal_range[tp][0], ordinal_range[tp][1])
        noise_rate_client = 0.6
        dataset_train_target, noisy_sample_idx, ordinal_level = local.aaai_IDN_noise(net=deepcopy(netglob).to(args.device), writer=writer,
                          args=args, dataset_train=dataset_train_target, global_model=False, name='true', generate_epoch=20, temperature=1, real_noise_rate=noise_rate_client)
        logging.info(f'client{idx}:std:{ordinal_client},Noise_rate:{noise_rate_client},Ordinal_level:{ordinal_level}')
        clients_noise_rate[idx] = noise_rate_client
        clients_ordinal_level[idx] = ordinal_level
        noisy_idx.extend(noisy_sample_idx.tolist())
    real_clean_noise_set = [[], np.array(easy_list), np.array(hard_list)]  # clean/random/ordinal
    return dataset_train_target, real_clean_noise_set, noisy_idx, clients_noise_rate, clients_ordinal_level

def _gaussian_mean_distance_by_class(classes, sigma):
    """Exact means after rounding and per-sample rejection of illegal/self labels."""
    import math
    scale = math.sqrt(2.0) * float(sigma)
    # Positive/negative offsets have the same Gaussian mass. erfc avoids
    # subtracting two CDF values close to one when sigma is small.
    mass = np.asarray([0.0] + [
        0.5 * (math.erfc((distance - 0.5) / scale)
               - math.erfc((distance + 0.5) / scale))
        for distance in range(1, classes)
    ])
    offsets = np.abs(np.arange(classes)[:, None] - np.arange(classes)[None, :])
    weights = mass[offsets]
    normalizers = weights.sum(axis=1)
    if not np.all(np.isfinite(normalizers)) or np.any(normalizers <= 0):
        raise ValueError('Gaussian sigma is numerically too extreme; use finite practical bounds such as 0.5 and 7.')
    # Normalize for each reference class BEFORE mixing class frequencies.
    return (weights * offsets).sum(axis=1) / normalizers


def _load_gaussian_noise_reference(path, n_clients, classes):
    """Read one fixed per-client noise profile; never average different runs."""
    import csv
    import math
    profile = {}
    with open(path, newline='', encoding='utf-8-sig') as handle:
        reader = csv.DictReader(handle)
        required = {'client', 'noise_rate', 'mean_noise_distance'}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError('Noise reference CSV needs client, noise_rate, mean_noise_distance.')
        for row in reader:
            client = int(row['client'])
            values = (float(row['noise_rate']), float(row['mean_noise_distance']))
            rate, distance = values
            if not all(math.isfinite(v) for v in values) or not 0 < rate <= 1 or not 1 <= distance <= classes - 1:
                raise ValueError(f'Invalid noise reference for client {client}: {values}')
            if client in profile and any(abs(a - b) > 1e-10 for a, b in zip(profile[client], values)):
                raise ValueError(f'Conflicting reference rows for client {client}; use one experiment only.')
            profile[client] = values
    if set(profile) != set(range(n_clients)):
        raise ValueError(f'Noise reference must contain exactly clients 0..{n_clients - 1}.')
    return profile


def add_limited_gaussian_noise(args, dict_users, targets):
    """LIMUC OLN with uniformly spaced client expected distances by default.

    Select floor(r*N) distinct samples with r~U(.5,.6). In distance_uniform
    mode, allocate targets in the common feasible distance interval and
    invert each client's expected distance to obtain its Gaussian std.
    Actual labels still use Gaussian rounding and per-sample rejection.
    sigma_uniform preserves the old RNG order and sampling behavior.
    An optional reference CSV instead fixes each client target distance/rate;
    clean partitions are unchanged and actual distances retain sampling error.
    """
    targets = np.asarray(targets)
    classes = int(args.n_classes)
    if classes < 2 or targets.ndim != 2 or targets.shape[1] != classes:
        raise ValueError('Gaussian OLN expects one-hot labels matching n_classes.')
    sigma_min = float(getattr(args, 'gaussian_sigma_min', 0.5))
    sigma_max = float(getattr(args, 'gaussian_sigma_max', 7.0))
    sampling = getattr(args, 'gaussian_client_sampling', 'distance_uniform')
    if sampling not in ('distance_uniform', 'sigma_uniform'):
        raise ValueError('Unknown Gaussian client sampling mode: ' + str(sampling))
    if not 0.0 < sigma_min < sigma_max < float('inf'):
        raise ValueError('Gaussian OLN requires finite 0 < sigma_min < sigma_max.')
    clean = np.argmax(targets, axis=1)
    noisy = targets.copy()
    rng = np.random.default_rng(args.seed)
    noisy_indices, clean_clients, noisy_clients = [], [], []
    rates, distances = [0.0] * args.n_clients, [0.0] * args.n_clients
    seen, client_indices = set(), []
    for client in range(args.n_clients):
        ids = np.asarray(sorted(dict_users[client]), dtype=np.int64)
        if len(np.unique(ids)) != len(ids) or seen.intersection(ids.tolist()):
            raise ValueError('Gaussian OLN requires disjoint client sample indices.')
        if len(ids) and (ids.min() < 0 or ids.max() >= len(clean)):
            raise IndexError('Client sample index outside the training set.')
        seen.update(ids.tolist())
        client_indices.append(ids)

    reference_path = getattr(args, 'gaussian_reference_csv', None)
    reference = _load_gaussian_noise_reference(reference_path, args.n_clients, classes) if reference_path else None
    plans = {}
    if reference is not None:
        lower_means = _gaussian_mean_distance_by_class(classes, sigma_min)
        upper_means = _gaussian_mean_distance_by_class(classes, sigma_max)
        logging.info('Gaussian OLN reference=%s; matching conditional expected distance, not exact empirical distance', reference_path)
        for client, ids in enumerate(client_indices):
            if not len(ids):
                raise ValueError(f'Client {client} has no training samples after Dirichlet partitioning; increase alpha.')
            rate, target = reference[client]
            # Independent streams: another client's sample count/rejection draws
            # cannot change this client's corruption choices or label draws.
            select_seed, label_seed = np.random.SeedSequence([int(args.seed), client, 9127]).spawn(2)
            select_rng = np.random.default_rng(select_seed)
            count = int(np.floor(rate * len(ids) + 0.5))
            chosen = select_rng.choice(ids, size=count, replace=False)
            frequencies = np.bincount(clean[chosen], minlength=classes).astype(float)
            if count:
                frequencies /= count
            lower = float(frequencies @ lower_means)
            upper = float(frequencies @ upper_means)
            effective = float(np.clip(target, lower, upper))
            lo, hi = sigma_min, sigma_max
            if count and upper - lower > 1e-12:
                for _ in range(55):
                    midpoint = lo + (hi - lo) / 2.0
                    if float(frequencies @ _gaussian_mean_distance_by_class(classes, midpoint)) < effective:
                        lo = midpoint
                    else:
                        hi = midpoint
            sigma = lo + (hi - lo) / 2.0 if count else sigma_min
            expected = float(frequencies @ _gaussian_mean_distance_by_class(classes, sigma))
            plans[client] = dict(rate=rate, chosen=chosen, frequencies=frequencies,
                                 sigma=sigma, target=target, expected=expected,
                                 lower=lower, upper=upper, effective=effective,
                                 rng=np.random.default_rng(label_seed))
            if target < lower - 1e-10 or target > upper + 1e-10:
                logging.warning('Gaussian OLN client=%d reference_target=%.6f outside feasible=[%.6f, %.6f]; nearest_expected=%.6f; clean partition unchanged',
                                client, target, lower, upper, expected)
            logging.info('Gaussian OLN client=%d clean_class_counts=%s selected_class_counts=%s reference_r=%.6f reference_distance=%.6f',
                         client, np.bincount(clean[ids], minlength=classes).tolist(),
                         np.bincount(clean[chosen], minlength=classes).tolist(), rate, target)
    elif sampling == 'distance_uniform':
        lower_means = _gaussian_mean_distance_by_class(classes, sigma_min)
        upper_means = _gaussian_mean_distance_by_class(classes, sigma_max)
        for client, ids in enumerate(client_indices):
            rate = float(rng.uniform(0.5, 0.6))
            chosen = rng.choice(ids, size=int(np.floor(rate * len(ids))), replace=False)
            frequencies = np.bincount(clean[chosen], minlength=classes).astype(float)
            if len(chosen):
                frequencies /= len(chosen)
            plans[client] = dict(rate=rate, chosen=chosen, frequencies=frequencies,
                                 sigma=sigma_min, target=0.0, expected=0.0)
        active = [client for client in plans if len(plans[client]['chosen'])]
        if active:
            lower = max(float(plans[c]['frequencies'] @ lower_means) for c in active)
            upper = min(float(plans[c]['frequencies'] @ upper_means) for c in active)
            if lower > upper + 1e-10:
                raise ValueError(
                    'No common feasible expected-noise-distance interval: '
                    f'lower={lower:.6f}, upper={upper:.6f}, sigma=[{sigma_min}, {sigma_max}]. '
                    'Widen sigma bounds or choose --gaussian-client-sampling sigma_uniform.')
            upper = max(lower, upper)
            # Equal-width strata midpoints, randomly assigned to client IDs.
            target_distances = lower + (np.arange(len(active)) + 0.5) * (upper - lower) / len(active)
            target_distances = rng.permutation(target_distances)
            logging.info('Gaussian OLN sampling=distance_uniform clients=%d common_distance_range=[%.6f, %.6f] sigma_bounds=[%.6f, %.6f]',
                         len(active), lower, upper, sigma_min, sigma_max)
            if upper - lower <= 1e-10:
                logging.warning('Gaussian OLN feasible distance interval is degenerate; distinct client expected distances cannot be generated.')
            for client, target in zip(active, target_distances):
                plan = plans[client]
                frequencies = plan['frequencies']
                lo, hi = sigma_min, sigma_max
                if float(frequencies @ upper_means) - float(frequencies @ lower_means) > 1e-12:
                    for _ in range(55):
                        midpoint = lo + (hi - lo) / 2.0
                        expected = float(frequencies @ _gaussian_mean_distance_by_class(classes, midpoint))
                        if expected < target:
                            lo = midpoint
                        else:
                            hi = midpoint
                    plan['sigma'] = lo + (hi - lo) / 2.0
                plan['target'] = float(target)
                plan['expected'] = float(frequencies @ _gaussian_mean_distance_by_class(classes, plan['sigma']))

    for client, ids in enumerate(client_indices):
        if reference is not None or sampling == 'distance_uniform':
            plan = plans[client]
            rate, sigma, chosen = plan['rate'], plan['sigma'], plan['chosen']
        else:
            # Preserve the original draw order, including label rejection draws.
            rate = float(rng.uniform(0.5, 0.6))
            sigma = float(rng.uniform(sigma_min, sigma_max))
            chosen = rng.choice(ids, size=int(np.floor(rate * len(ids))), replace=False)
        count = len(chosen)
        label_rng = plans[client]['rng'] if reference is not None else rng
        for index in chosen:
            original = int(clean[index])
            while True:
                candidate = int(np.rint(label_rng.normal(loc=original, scale=sigma)))
                if 0 <= candidate < classes and candidate != original:
                    break
            noisy[index] = 0
            noisy[index, candidate] = 1
        changed = np.argmax(noisy[ids], axis=1) != clean[ids]
        assert int(changed.sum()) == count
        rates[client] = count / len(ids) if len(ids) else 0.0
        distances[client] = float(np.abs(np.argmax(noisy[chosen], axis=1) - clean[chosen]).mean()) if count else 0.0
        noisy_indices.extend(chosen.tolist())
        (noisy_clients if count else clean_clients).append(client)
        logging.info('Gaussian OLN client=%d n=%d prescribed_r=%.6f sigma=%.6f changed=%d actual_r=%.6f mean_noise_distance=%.6f',
                     client, len(ids), rate, sigma, count, rates[client], distances[client])
        if reference is not None or sampling == 'distance_uniform':
            logging.info('Gaussian OLN client=%d target_mean_distance=%.6f expected_mean_distance=%.6f actual_mean_distance=%.6f',
                         client, plan['target'], plan['expected'], distances[client])
        if reference is not None:
            logging.info('Gaussian OLN reference_match client=%d target=%.6f effective_target=%.6f feasible=[%.6f, %.6f] expected=%.6f actual=%.6f actual_minus_target=%+.6f',
                         client, plan['target'], plan['effective'], plan['lower'], plan['upper'],
                         plan['expected'], distances[client], distances[client] - plan['target'])
    groups = [np.asarray(clean_clients, dtype=int), np.asarray([], dtype=int), np.asarray(noisy_clients, dtype=int)]
    return noisy, groups, noisy_indices, rates, distances
