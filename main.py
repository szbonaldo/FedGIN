import logging
import os
import random
from copy import deepcopy
import numpy as np
import torch
import torch.nn as nn
from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from sklearn.mixture import GaussianMixture
from torch.backends import cudnn
from torch.utils.data import DataLoader
from tqdm import tqdm
from dataset.dataset import get_dataset
from model.build_model import build_model
from utils.FedAvg import FedAvg, FedAvg_GMM
import torch.nn.functional as F
from utils.evaluations import globaltest as _legacy_globaltest, MAE
from utils.generate_likelyhood_noise import add_likelyhood_noise, add_likelyhood_noise_v2, add_likelyhood_noise_aaai
from utils.local_training_init_corr import LocalUpdate
from utils.options import args_parser
from utils.utils import set_seed, set_output_files, add_random_noise, add_ordinal_noise, get_output, DaAgg, \
    get_current_consistency_weight, noise_visual, lid_term
from sklearn.metrics import balanced_accuracy_score, accuracy_score, confusion_matrix, multilabel_confusion_matrix
from sklearn.metrics import cohen_kappa_score

import seaborn as sns


np.set_printoptions(threshold=np.inf)


# CG only: one validation inference serves all four reference labels.
# This state stays in the main process; it is not attached to DataLoader datasets.
_cg_monitor = {}


def _selection_score(original, args):
    return _cg_monitor['selection_f1'] if args.dataset == 'CG' else original



def _normalize_client_metrics(metrics, counts):
    means = np.divide(metrics, counts, out=np.full_like(metrics, np.nan, dtype=float), where=counts > 0)
    for column in range(means.shape[1]):
        values = means[:, column]
        finite = np.isfinite(values)
        if not finite.any():
            means[:, column] = 0.0
            continue
        values[~finite] = values[finite].min()
        span = values.max() - values.min()
        means[:, column] = (values - values.min()) / span if span > 0 else 0.0
    return means


def globaltest(rnd, net, test_dataset, args, name=1, cg_model=1):
    if args.dataset != 'CG':
        return _legacy_globaltest(rnd, net, test_dataset, args, name=name)
    from utils.fedtry2_diagnostics import evaluate_round
    state = _cg_monitor
    if cg_model == 1:
        state['round'] += 1
    round_number = state['round']
    suffix = '' if cg_model == 1 else '_model2'
    metrics, _, predictions = evaluate_round(
        net, test_dataset, args, round_number, state['run'], state['output_dir'],
        split='validation' + suffix, return_predictions=True)
    state['selection_f1'] = float(metrics['selection_f1'])
    logging.info('CG validation round=%d model=%d: mean Macro-F1 over MV/DS/GLAD/MACE=%.6f',
                 round_number, cg_model, state['selection_f1'])
    if cg_model == 1 and state['selection_f1'] > state['best_f1']:
        state['best_f1'] = state['selection_f1']
        torch.save(net.state_dict(), os.path.join(state['output_dir'],
                   f"model_best_run{state['run']}.pth"))
        logging.info('CG best validation four-reference Macro-F1=%.6f at round=%d',
                     state['best_f1'], round_number)
    # Test monitoring is never used for checkpoint selection.
    evaluate_round(net, state['test_dataset'], args, round_number, state['run'],
                   state['output_dir'], split='test' + suffix)
    return predictions


if __name__ == '__main__':
    acc_best = 0
    args = args_parser()
    # Fail explicitly for names with no training branch instead of silently doing no training.
    supported_methods = ('FedAVG', 'Fedtry2', 'Fedtry', 'FedRN', 'FedLSR', 'FedDiv',
                         'FedELC', 'FedCorr', 'FedDivideMix', 'FedGCE', 'FedSCE', 'FedELR', 'FedNoRo')
    if args.exp not in supported_methods:
        raise ValueError(f'No implementation for {args.exp} in this EyePACS project. '
                         f'Available branches: {supported_methods}')
    if args.dataset == 'CG' and args.exp == 'Fedtry':
        raise ValueError('CG supports Fedtry2; legacy Fedtry reloads a hard-coded Adience checkpoint.')
    if args.dataset == 'CG' and not args.train:
        raise ValueError('CG training requires --train 1; validation and test run automatically every round.')
    args.num_users = args.n_clients
    os.environ['CUDA_VISIBLE_DEVICES'] = args.gpu
    args.device = "cuda" if torch.cuda.is_available() else "cpu"

    # ------------------------------ deterministic or not ------------------------------
    if args.deterministic:
        cudnn.benchmark = False
        cudnn.deterministic = True
        set_seed(args.seed)

    # ------------------------------ output files ------------------------------
    writer, models_dir = set_output_files(args)

    # ------------------------------ dataset ------------------------------

    dataset_train, dataset_valid, dataset_test, dict_users = get_dataset(args)
    logging.info(
        f"train: {np.sum(dataset_train.targets, axis=0)}, total: {len(dataset_train.targets)}")
    logging.info(
        f"test: {np.sum(dataset_test.targets, axis=0)}, total: {len(dataset_test.targets)}")

    # ---------------------Add Noise ---------------------------
    y_train_real = deepcopy(dataset_train.labels)
    if args.dataset == 'CG':
        # MV is a diagnostic reference, never a replacement for marker training labels.
        y_train_real = dataset_train.cg_reference_labels['MV'].copy()
    # IDN/DNN noise
    if args.train:
        y_train = np.array(dataset_train.targets)
        # y_train_noisy, real_clean_noise_set, noisy_sample_idx, clients_noise_rate, clients_ordinal_level = add_likelyhood_noise_v2(
        #     args, dict_users, y_train, writer, dataset_train)
        if args.dataset == 'CG':
            from dataset.crowdgleason import initialize_cg_annotations
            y_train_noisy, real_clean_noise_set, noisy_sample_idx, clients_noise_rate, clients_ordinal_level = initialize_cg_annotations(
                args, dataset_train, dict_users, models_dir)
        elif args.dataset == 'LIDC':
            # Reader corruption is applied once; do not add synthetic noise to LIDC again.
            from dataset.lidc_labels import add_reader_noise
            y_train_noisy, real_clean_noise_set, noisy_sample_idx, clients_noise_rate, clients_ordinal_level = add_reader_noise(
                args, dataset_train, dict_users, models_dir)
        elif args.dataset == 'LIMUC':
            # Paper OLN: Gaussian std is used directly; never enter the IDN debug exit.
            from utils.generate_likelyhood_noise import add_limited_gaussian_noise
            y_train_noisy, real_clean_noise_set, noisy_sample_idx, clients_noise_rate, clients_ordinal_level = add_limited_gaussian_noise(
                args, dict_users, y_train)
        else:
            y_train_noisy, real_clean_noise_set, noisy_sample_idx, clients_noise_rate, clients_ordinal_level = add_likelyhood_noise_aaai(
                args, dict_users, y_train, writer, dataset_train)   # IDN
            torch.save(noisy_sample_idx, "IDN_noisy_idx_1039.pt")
            # exit(1)  # Continue into training after the existing noise generation.
        # noise_user_id, y_train_noisy, real_clean_noise_set, noisy_sample_idx, clients_noise_rate, clients_ordinal_level = add_likelyhood_noise(args, dict_users, y_train, writer, dataset_train)
        if args.dataset not in ('LIDC', 'LIMUC', 'CG'):  # These branches log actual rates; avoid a shared debug image.
            noise_visual(args, y_train_real, y_train_noisy, dict_users, real_clean_noise_set[1], real_clean_noise_set[2])
        logging.info(clients_noise_rate)
        logging.info(clients_ordinal_level)
        dataset_train.targets = y_train_noisy
        dataset_train.labels = np.argmax(dataset_train.targets, axis=1)
        if args.dataset == 'ISUP' or args.dataset == 'f17k' or args.dataset == 'LIMUC' or args.dataset == 'knee':   # generate noise for torchvision.datasets.ImageFolder
            modified_samples = [(t[0], int(dataset_train.labels[i])) for i, t in enumerate(dataset_train.samples)]
            dataset_train.samples = modified_samples

        # ------------------------------ local settings ------------------------------
        user_id = list(range(args.n_clients))
        dict_len = [len(dict_users[idx]) for idx in user_id]
        # ------------------------------ begin training ------------------------------
        for run in range(0, args.runs):
            if args.dataset == 'CG':
                _cg_monitor.clear()
                _cg_monitor.update(run=run, output_dir=models_dir, test_dataset=dataset_test,
                                   round=0, best_f1=-float('inf'), selection_f1=-float('inf'))
            trainer_locals = []
            netglob = build_model(args)
            # netglob.fc = CoralLayer(size_in=512, num_classes=args.n_classes)
            # netglob = vit_b_16(weights=vit_b_16)
            # netglob.heads.head = nn.Linear(netglob.heads.head.in_features, args.n_classes)

            net_local = deepcopy(netglob)
            if args.dataset == 'ISUP' or args.dataset == 'f17k' or args.dataset == 'LIMUC' or args.dataset == 'knee':
                for i in user_id:
                    trainer_locals.append(LocalUpdate(  # 这个里包含了每个客户端的样本数和类别数
                        args, i, dataset_train, dict_users[i], name='ISUP'))
            else:
                for i in user_id:
                    trainer_locals.append(LocalUpdate(  # 这个里包含了每个客户端的样本数和类别数
                        args, i, dataset_train, dict_users[i]))
            set_seed(int(run))
            logging.info(
                f"\n===============================> beging, run: {run} <===============================\n")
            best_performance = 0.
            best_performance2 = 0.
            if args.exp == 'FedELC':
                GFLOPs = 0
                # ------------------------ Stage 1: warm up ------------------------
                for rnd in range(args.s1):
                    w_locals, loss_locals = [], []
                    for idx in user_id:  # training over the subset
                        local = trainer_locals[idx]
                        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        #              record_shapes=True,
                        #              with_flops=True) as prof:
                        w_local, loss_local = local.train_LA(
                            net=deepcopy(netglob).to(args.device), writer=writer)

                        # store every updated model
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{idx}', loss_local, rnd)
                    #     total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                    #     gflops = ((total_flops / 1e9) / float(len(local.ldr_train.dataset)))
                    #     logging.info(f'Total train-step FLOPs = {gflops} G')
                    #     GFLOPs += gflops
                    # GFLOPs = GFLOPs / args.n_clients
                    # logging.info(f'Stage1 GFLOPs = {GFLOPs} G')
                    GFLOPs = 0

                    w_locals_last = deepcopy(w_locals)
                    dict_len = [len(dict_users[idx]) for idx in user_id]
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                            args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            # save model
                            logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                            logging.info('\n')
                            torch.save(netglob.state_dict(), models_dir + f'/stage1_model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                            rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                #  ------------------------ client selection ------------------------
                model_path = models_dir + f'/stage1_model_best_run{run}.pth'
                logging.info(
                    f"********************** load model from: {model_path} **********************")
                netglob.load_state_dict(torch.load(model_path))
                loader = DataLoader(dataset=dataset_train, batch_size=32, shuffle=False, num_workers=4)
                criterion = nn.CrossEntropyLoss(reduction='none')
                local_output, loss = get_output(
                    loader, netglob.to(args.device), args, False, criterion)
                metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                num = np.zeros((args.n_clients, args.n_classes)).astype("float")
                for id in range(args.n_clients):
                    idxs = dict_users[id]
                    for idx in idxs:
                        c = dataset_train.labels[idx]
                        num[id, c] += 1
                        metrics[id, c] += loss[idx]
                metrics = _normalize_client_metrics(metrics, num)
                vote = []
                vote_ordi = []
                for i in range(9):
                    gmm = GaussianMixture(n_components=2, random_state=i).fit(metrics)
                    gmm_pred = gmm.predict(metrics)
                    noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                    noisy_clients = set(list(noisy_clients))
                    vote.append(noisy_clients)

                    ordi_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                    ordi_noisy_clients = set(list(ordi_noisy_clients))
                    vote_ordi.append(ordi_noisy_clients)
                cnt = []
                cnt_ordi = []
                for i in vote:
                    print(i)
                    cnt.append(vote.count(i))
                for i in vote_ordi:
                    print(i)
                    cnt_ordi.append(vote_ordi.count(i))
                noisy_clients = list(vote[cnt.index(max(cnt))])
                ordi_noisy_clients = list(vote_ordi[cnt_ordi.index(max(cnt_ordi))])
                logging.info(
                    f"selected random noisy clients: {noisy_clients}")
                noisy_clients = list(set(noisy_clients) | set(ordi_noisy_clients))
                logging.info(
                    f"selected noisy clients: {noisy_clients}")
                clean_clients = list(set(user_id) - set(noisy_clients))
                logging.info(f"selected clean clients: {clean_clients}")
                # ------------------------ Stage 2: ------------------------
                BACC = []
                for rnd in range(args.s1, args.end_epoch):
                    w_locals, loss_locals = [], []
                    weight_kd = get_current_consistency_weight(
                        rnd, args.begin, args.end_epoch) * 0.8
                    writer.add_scalar(f'train/w_kd', weight_kd, rnd)
                    for idx in user_id:  # training over the subset
                        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        #              record_shapes=True,
                        #              with_flops=True) as prof:
                        local = trainer_locals[idx]
                        if idx in clean_clients:
                            w_local, loss_local = local.train_LA(
                                net=deepcopy(netglob).to(args.device), writer=writer)
                        else:
                            w_local = local.train_FedELC(
                                student_net=deepcopy(netglob).to(args.device),
                                teacher_net=deepcopy(netglob).to(args.device), writer=writer, weight_kd=weight_kd)
                        # store every updated model
                        w_locals.append(deepcopy(w_local))
                    #     total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                    #     gflops = ((total_flops / 1e9) / float(len(local.ldr_train.dataset)))
                    #     logging.info(f'Total train-step FLOPs = {gflops} G')
                    #     GFLOPs += gflops
                    # GFLOPs = GFLOPs / args.n_clients
                    # logging.info(f'Stage2 GFLOPs = {GFLOPs} G')
                    GFLOPs = 0
                    dict_len = [len(dict_users[idx]) for idx in user_id]
                    w_glob_fl = DaAgg(
                        w_locals, dict_len, ordi_noisy_clients, noisy_clients)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                            args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            # save model
                            logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                            logging.info('\n')
                            torch.save(netglob.state_dict(), models_dir + f'/stage2_model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                            rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')
                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')
                # total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                # gflops = ((total_flops / 1e9) / (float(6712))) / 100 / 20
                # logging.info(f'Total train-step FLOPs = {gflops} G')
                # GFLOPs += gflops


            if args.exp == 'FedRN':
                # Arbitrary gaussian noise
                gaussian_noise = torch.randn(1, 3, 224, 224)
                CosineSimilarity = torch.nn.CosineSimilarity()
                m = 0.3  # active client ratio
                k_ = 2   # neighbours
                a = 0.6  # weight of expert
                for rnd in range(0, args.end_epoch):
                    GFLOPs = 0
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                        run, rnd))
                    active_clients = random.sample(user_id, int(args.n_clients * m))
                    w_locals, loss_locals = [], []
                    if rnd < 50:    # warm-up
                        for i in active_clients:  # training over the subset
                            local = trainer_locals[i]
                            # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            #              record_shapes=True,
                            #              with_flops=True) as prof:
                            w_local, loss_local = local.train_RN_phase1(net=deepcopy(netglob).to(args.device),
                                                                        gaussian_noise=deepcopy(gaussian_noise),
                                                                        deval=dataset_valid)
                            w_locals.append(deepcopy(w_local))
                            loss_locals.append(deepcopy(loss_local))
                            writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                        #     total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                        #     gflops = ((total_flops / 1e9) / float(len(local.ldr_train.dataset)))
                        #     logging.info(f'Total train-step FLOPs = {gflops} G')
                        #     GFLOPs += gflops
                        # GFLOPs = GFLOPs / len(active_clients)
                        # logging.info(f'Stage1 GFLOPs = {GFLOPs} G')
                        # GFLOPs = 0
                        w_glob_fl = FedAvg(w_locals, np.array(dict_len)[active_clients].tolist())
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                    else:
                        dict_clean = deepcopy(dict_len)
                        for i in active_clients:  # training over the subset
                            local = trainer_locals[i]
                            # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            #              record_shapes=True,
                            #              with_flops=True) as prof:
                            # Get similarity, expertise values
                            sim_list = []
                            exp_list = []
                            for user in range(args.n_clients):
                                sim = CosineSimilarity(
                                    local.arbitrary_output.to(args.device),
                                    trainer_locals[user].arbitrary_output.to(args.device),
                                ).item()
                                exp = trainer_locals[user].expertise
                                sim_list.append(sim)
                                exp_list.append(exp)
                            # Normalize similarity & expertise values
                            sim_list = [(sim - min(sim_list)) / max(max(sim_list) - min(sim_list), 1e-12) for sim in sim_list]
                            exp_list = [(exp - min(exp_list)) / max(max(exp_list) - min(exp_list), 1e-12) for exp in exp_list]
                            # Compute & sort scores
                            prev_score = a * exp_list[i] + (1 - a)
                            score_list = []
                            for neighbor_idx, (exp, sim) in enumerate(zip(exp_list, sim_list)):
                                if neighbor_idx != i:
                                    score = a * exp + (1 - a) * sim
                                    score_list.append([score, neighbor_idx])
                            score_list.sort(key=lambda x: x[0], reverse=True)
                            # Get top-k neighbors
                            neighbor_list = []
                            neighbor_score_list = []
                            for k in range(k_):
                                neighbor_score, neighbor_idx = score_list[k]
                                neighbor_net = deepcopy(trainer_locals[neighbor_idx].net1)
                                neighbor_list.append(neighbor_net)
                                neighbor_score_list.append(neighbor_score)
                            w_local, loss_local, num = local.train_RN_phase2(deepcopy(netglob).to(args.device),
                                                                             prev_score,
                                                                             neighbor_list,
                                                                             neighbor_score_list,
                                                                             dataset_valid,
                                                                             deepcopy(gaussian_noise))
                            w_locals.append(deepcopy(w_local))
                            loss_locals.append(deepcopy(loss_local))
                            dict_clean[i] = num
                        #     total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                        #     gflops = ((total_flops / 1e9) / float(len(local.ldr_train.dataset)))
                        #     logging.info(f'Total train-step FLOPs = {gflops} G')
                        #     GFLOPs += gflops
                        # GFLOPs = GFLOPs / len(active_clients)
                        # logging.info(f'Stage2 GFLOPs = {GFLOPs} G')
                        # GFLOPs = 0
                        logging.info(dict_clean)
                        w_glob_fl = FedAvg(w_locals, np.array(dict_clean)[active_clients].tolist())
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'FedLSR':
                GFLOPs = 0
                for rnd in range(0, args.end_epoch):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                        run, rnd))
                    w_locals, loss_locals = [], []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        #              record_shapes=True,
                        #              with_flops=True) as prof:
                        w_local, loss_local = local.train_LSR(rnd, net=deepcopy(netglob).to(args.device),
                                                              writer=writer)
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                        # total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                        # gflops = ((total_flops / 1e9) / float(len(local.ldr_train.dataset)))
                        # print(f'Total train-step FLOPs = {gflops} G')
                        # GFLOPs += gflops
                    # GFLOPs = GFLOPs / args.n_clients
                    # print(f'Stage1 GFLOPs = {GFLOPs} G')
                    # GFLOPs = 0
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'FedDiv':
                mean_cach = []
                var_cach = []
                weight_cach = []
                omiga = 0.3  # client train ratio
                Twu = 10    # local warm-up rounds
                T = 5   # local epoch
                GFLOPs = 0
                for cl in range(args.n_clients):
                    mod = GaussianMixture(n_components=2, random_state=cl).fit(torch.randn(1024, 1))
                    idx = np.argsort(mod.means_.sum(1))  # 0:clean,1:noisy
                    mean_cach.append(mod.means_[idx])  # init Wk
                    var_cach.append(mod.covariances_[idx])
                    weight_cach.append(mod.weights_[idx])
                mean_cach = np.array(mean_cach)
                var_cach = np.array(var_cach)
                weight_cach = np.array(weight_cach)
                for rnd in range(0, args.end_epoch):

                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals, loss_locals = [], []
                    mean_glob = FedAvg_GMM(mean_cach, dict_len)
                    var_glob = FedAvg_GMM(var_cach, dict_len)
                    weight_glob = FedAvg_GMM(weight_cach, dict_len)
                    if rnd == 0:  # warm-up
                        for a in range(5):
                            for i in tqdm(user_id):  # training over the subset
                                # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                                #              record_shapes=True,
                                #              with_flops=True) as prof:
                                local = trainer_locals[i]
                                w_local = local.local_warmup(net=deepcopy(netglob).to(args.device), T=Twu)
                                w_locals.append(deepcopy(w_local))
                            #     total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                            #     gflops = (total_flops / 1e9) / (float(len(local.ldr_train.dataset)))
                            #     logging.info(f'Total train-step FLOPs = {gflops} G')
                            #     GFLOPs += gflops
                            # GFLOPs = GFLOPs / args.n_clients
                            # logging.info(f'warm1 GFLOPs = {GFLOPs} G')
                            GFLOPs = 0
                            w_glob_fl = FedAvg(w_locals, dict_len)
                            netglob.load_state_dict(deepcopy(w_glob_fl))
                            w_locals, loss_locals = [], []

                    active_clients = random.sample(user_id, int(args.n_clients * omiga))
                    for i in active_clients:  # training over the subset
                        local = trainer_locals[i]
                        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        #              record_shapes=True,
                        #              with_flops=True) as prof:
                        w_local, local_mean, local_var, local_weight = local.train_Div(rnd,
                                                                                       net=deepcopy(netglob).to(
                                                                                           args.device),
                                                                                       writer=writer,
                                                                                       mean_glob=mean_glob,
                                                                                       var_glob=var_glob,
                                                                                       weight_glob=weight_glob, T=T)
                        w_locals.append(deepcopy(w_local))
                        mean_cach[i] = local_mean
                        var_cach[i] = local_var
                        weight_cach[i] = local_weight
                    #     total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                    #     gflops = (total_flops / 1e9) / (float(len(local.ldr_train.dataset)))
                    #     logging.info(f'Total train-step FLOPs = {gflops} G')
                    #     GFLOPs += gflops
                    # GFLOPs = GFLOPs / len(active_clients)
                    # logging.info(f'stage2 GFLOPs = {GFLOPs} G')
                    GFLOPs = 0
                    w_glob_fl = FedAvg(w_locals, np.array(dict_len)[active_clients].tolist())
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                            args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                            rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')



            if args.exp == 'FedCorr':
                LID_accumulative_client = np.zeros(args.n_clients)
                for rnd in range(args.T1):
                    # ------------------------ Stage 1: pre-process ------------------------
                    LID_client = np.zeros(args.n_clients)
                    loss_whole = np.zeros(len(dataset_train))
                    loss_accumulative_whole = np.zeros(len(dataset_train))

                    if rnd == 0:
                        mu_list = np.zeros(args.n_clients)
                    else:
                        mu_list = estimated_noisy_level
                    prob = [1 / args.n_clients] * args.n_clients
                    for _ in range(int(args.n_clients)):
                        idxs_users = np.random.choice(range(args.n_clients), 1, p=prob)
                        w_locals = []
                        for idx in idxs_users:
                            prob[idx] = 0
                            if sum(prob) > 0:
                                prob = [prob[i] / sum(prob) for i in range(len(prob))]
                            # proximal term operation
                            mu_i = mu_list[idx]
                            sample_idx = np.array(list(dict_users[idx]))
                            local = trainer_locals[idx]
                            w_local, loss_local = local.train_FedCorr(net=deepcopy(net_local).to(args.device),
                                                                      w_g=netglob.to(args.device), mu=mu_i)
                            net_local.load_state_dict(deepcopy(w_local))
                            w_locals.append(deepcopy(w_local))
                            local_output, loss = local.get_output(net_local.to(args.device))
                            LID_local = list(lid_term(local_output, local_output))
                            loss_whole[sample_idx] = loss
                            LID_client[idx] = np.mean(LID_local)
                        dict_len = [len(dict_users[idx]) for idx in idxs_users]
                        w_glob = FedAvg(w_locals, dict_len)
                        netglob.load_state_dict(deepcopy(w_glob))
                    LID_accumulative_client = LID_accumulative_client + np.array(LID_client)
                    logging.info(f'LID_client:{LID_accumulative_client}')
                    loss_accumulative_whole = loss_accumulative_whole + np.array(loss_whole)

                    # Apply Gaussian Mixture Model to LID
                    gmm_LID_accumulative = GaussianMixture(n_components=3, random_state=args.seed).fit(
                        np.array(LID_accumulative_client).reshape(-1, 1))
                    labels_LID_accumulative = gmm_LID_accumulative.predict(
                        np.array(LID_accumulative_client).reshape(-1, 1))
                    clean_label = np.argsort(gmm_LID_accumulative.means_[:, 0])[0]
                    noisy_set = np.where(labels_LID_accumulative != clean_label)[0]
                    clean_set = np.where(labels_LID_accumulative == clean_label)[0]
                    logging.info(f'noisy_set:{noisy_set}')
                    logging.info(f'clean_set:{clean_set}')
                    estimated_noisy_level = np.zeros(args.n_clients)

                    for client_id in noisy_set:
                        sample_idx = np.array(list(dict_users[client_id]))
                        loss = np.array(loss_accumulative_whole[sample_idx])
                        gmm_loss = GaussianMixture(n_components=2, random_state=args.seed).fit(
                            np.array(loss).reshape(-1, 1))
                        labels_loss = gmm_loss.predict(np.array(loss).reshape(-1, 1))
                        gmm_clean_label_loss = np.argsort(gmm_loss.means_[:, 0])[0]
                        pred_n = np.where(labels_loss.flatten() != gmm_clean_label_loss)[0]
                        estimated_noisy_level[client_id] = len(pred_n) / len(sample_idx)
                    logging.info(f'estimated_noisy_level:{estimated_noisy_level}')

                    if args.correction:
                        for idx in noisy_set:
                            local = trainer_locals[idx]
                            sample_idx = np.array(list(dict_users[idx]))
                            loss = np.array(loss_accumulative_whole[sample_idx])
                            local_output, _ = local.get_output(netglob.to(args.device))
                            relabel_idx = (-loss).argsort()[
                                          :int(len(sample_idx) * estimated_noisy_level[idx] * args.relabel_ratio)]
                            relabel_idx = list(
                                set(np.where(np.max(local_output, axis=1) > args.confidence_thres)[0]) & set(
                                    relabel_idx))
                            dataset_train.labels[sample_idx[relabel_idx]] = np.argmax(local_output, axis=1)[relabel_idx]
                            dataset_train.targets = F.one_hot(torch.from_numpy(dataset_train.labels),
                                                              num_classes=args.n_classes).cpu().numpy().astype(
                                np.float32)
                    trainer_locals = []
                    for i in user_id:
                        trainer_locals.append(LocalUpdate(  # 这个里包含了每个客户端的样本数和类别数
                            args, i, dataset_train, dict_users[i]))
                # reset the beta,
                args.beta = 0

                # ---------------------------- second stage training -------------------------------
                if args.fine_tuning:
                    selected_clean_idx = np.where(estimated_noisy_level <= args.clean_set_thres)[0]
                    prob = np.zeros(args.n_clients)
                    prob[selected_clean_idx] = 1 / len(selected_clean_idx)
                    m = max(int(args.frac2 * args.n_clients), 1)  # num_select_clients
                    m = min(m, len(selected_clean_idx))
                    netglob = deepcopy(netglob)
                    # add fl training
                    for rnd in range(args.T2):
                        w_locals, loss_locals = [], []
                        idxs_users = np.random.choice(range(args.n_clients), m, replace=False, p=prob)
                        for idx in idxs_users:  # training over the subset
                            local = trainer_locals[idx]
                            w_local, loss_local = local.train_FedCorr(net=deepcopy(netglob).to(args.device),
                                                                      w_g=netglob.to(args.device), mu=0)
                            w_locals.append(deepcopy(w_local))  # store every updated model
                            loss_locals.append(deepcopy(loss_local))

                        dict_len = [len(dict_users[idx]) for idx in idxs_users]
                        w_glob_fl = FedAvg(w_locals, dict_len)
                        netglob.load_state_dict(deepcopy(w_glob_fl))

                        if rnd % 1 == 0:
                            logging.info(
                                "\n------------------------------> val, run: %d, fine_tuning_round: %d <------------------------------" % (
                                    run, rnd))
                            result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                                args=args)
                            acc = accuracy_score(dataset_valid.labels, result)
                            bacc = balanced_accuracy_score(dataset_valid.labels, result)
                            cm = confusion_matrix(dataset_valid.labels, result)
                            coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                            if _selection_score(bacc, args) > best_performance:
                                best_performance = _selection_score(bacc, args)
                                # save model
                                logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                                logging.info('\n')
                                torch.save(netglob.state_dict(), models_dir + f'/finetuning_model_best_run{run}.pth')
                            logging.info(
                                "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                                rnd, acc, bacc, coppa))
                            logging.info('\n')
                            logging.info(cm)
                            writer.add_scalar(f'test/coppa', coppa, rnd)
                            writer.add_scalar(f'test/acc', acc, rnd)
                            writer.add_scalar(f'test/bacc', bacc, rnd)
                            logging.info('\n')

                    # if args.correction:
                    #     relabel_idx_whole = []
                    #     for idx in noisy_set:
                    #         local = trainer_locals[idx]
                    #         sample_idx = np.array(list(dict_users[idx]))
                    #         glob_output, _ = local.get_output(netglob.to(args.device))
                    #         y_predicted = np.argmax(glob_output, axis=1)
                    #         relabel_idx = np.where(np.max(glob_output, axis=1) > args.confidence_thres)[0]
                    #         dataset_train.labels[sample_idx[relabel_idx]] = y_predicted[relabel_idx]
                    #         dataset_train.targets = F.one_hot(torch.from_numpy(dataset_train.labels),
                    #                                           num_classes=args.n_classes).cpu().numpy().astype(
                    #             np.float32)
                    # trainer_locals = []
                    # for i in user_id:
                    #     trainer_locals.append(LocalUpdate(  # 这个里包含了每个客户端的样本数和类别数
                    #         args, i, dataset_train, dict_users[i]))
                # ---------------------------- third stage training -------------------------------
                # third stage hyper-parameter initialization
                m = max(int(args.frac2 * args.n_clients), 1)  # num_select_clients
                prob = [1 / args.n_clients for i in range(args.n_clients)]

                for rnd in range(args.T3):
                    w_locals, loss_locals = [], []
                    idxs_users = np.random.choice(range(args.n_clients), m, replace=False, p=prob)
                    for idx in idxs_users:  # training over the subset
                        local = trainer_locals[idx]
                        w_local, loss_local = local.train_FedCorr(net=deepcopy(netglob).to(args.device),
                                                                  w_g=netglob.to(args.device), mu=0)
                        w_locals.append(deepcopy(w_local))  # store every updated model
                        loss_locals.append(deepcopy(loss_local))
                    dict_len = [len(dict_users[idx]) for idx in idxs_users]
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))
                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, train_round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                            args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            # save model
                            logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                            logging.info('\n')
                            torch.save(netglob.state_dict(), models_dir + f'/train_model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd + args.T2)
                        writer.add_scalar(f'test/acc', acc, rnd + args.T2)
                        writer.add_scalar(f'test/bacc', bacc, rnd + args.T2)
                        logging.info('\n')
                torch.save(netglob.state_dict(), models_dir + f'/model_last_run{run}.pth')

            if args.exp == 'FedDivideMix':
                netglob2 = build_model(args)
                all_loss = [[], []]
                for rnd in range(0, args.end_epoch):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                        run, rnd))
                    w_locals, loss_locals = [], []
                    w_locals2, loss_locals2 = [], []
                    if rnd < 20:    # warm
                        for i in tqdm(user_id):  # training over the subset
                            local = trainer_locals[i]
                            w_local, loss_local, w_local2, loss_local2 = local.train_DM(rnd, net1=deepcopy(netglob).to(args.device), net2=deepcopy(netglob2).to(args.device), writer=writer)
                            w_locals.append(deepcopy(w_local))
                            loss_locals.append(deepcopy(loss_local))
                            w_locals2.append(deepcopy(w_local2))
                            loss_locals2.append(deepcopy(loss_local2))
                            writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                            torch.cuda.empty_cache()
                        w_glob_fl = FedAvg(w_locals, dict_len)
                        w_glob_fl2 = FedAvg(w_locals2, dict_len)
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                        netglob2.load_state_dict(deepcopy(w_glob_fl2))
                    else:
                        for i in tqdm(user_id):  # training over the subset
                            local = trainer_locals[i]
                            w_local, loss_local, w_local2, loss_local2 = local.train_DM(rnd, net1=deepcopy(netglob).to(args.device), net2=deepcopy(netglob2).to(args.device), writer=writer)
                            w_locals.append(deepcopy(w_local))
                            loss_locals.append(deepcopy(loss_local))
                            w_locals2.append(deepcopy(w_local2))
                            loss_locals2.append(deepcopy(loss_local2))
                            writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                            torch.cuda.empty_cache()
                        w_glob_fl = FedAvg(w_locals, dict_len)
                        w_glob_fl2 = FedAvg(w_locals2, dict_len)
                        netglob.load_state_dict(deepcopy(w_glob_fl))
                        netglob2.load_state_dict(deepcopy(w_glob_fl2))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(coppa, args) > best_performance:
                            best_performance = _selection_score(coppa, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                        result = globaltest(rnd, deepcopy(netglob2).to(args.device), test_dataset=dataset_valid,
                                            args=args, cg_model=2)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(coppa, args) > best_performance2:
                            best_performance2 = _selection_score(coppa, args)
                            torch.save(netglob2.state_dict(), models_dir + f'/model_best2_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test2/acc', acc, rnd)
                        writer.add_scalar(f'test2/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')
                        torch.save(netglob2.state_dict(), models_dir + f'/model2_{rnd}_run{run}.pth')

            if args.exp == 'FedGCE':
                for rnd in range(0, args.end_epoch):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                        run, rnd))
                    w_locals, loss_locals = [], []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        w_local, loss_local = local.train_GCE(rnd, net=deepcopy(netglob).to(args.device), writer=writer)
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'FedSCE':
                for rnd in range(0, args.end_epoch):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                        run, rnd))
                    w_locals, loss_locals = [], []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        w_local, loss_local = local.train_SCE(rnd, net=deepcopy(netglob).to(args.device), writer=writer)
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'FedELR':
                for rnd in range(0, args.end_epoch):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                        run, rnd))
                    w_locals, loss_locals = [], []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        w_local, loss_local = local.train_ELR(rnd, net=deepcopy(netglob).to(args.device), writer=writer)
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'FedNoRo':
                GFLOPs = 0
                # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                #              record_shapes=True,
                #              with_flops=True) as prof:
                # ------------------------ Stage 1: warm up ------------------------
                if args.warm:
                    vote_ordi = [0] * args.n_clients
                    vote_easy = [0] * args.n_clients
                    metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                    for rnd in range(args.s1):
                        w_locals, loss_locals = [], []
                        for idx in user_id:  # training over the subset
                            local = trainer_locals[idx]
                            w_local, loss_local = local.train_LA(
                                net=deepcopy(netglob).to(args.device), writer=writer)

                            # store every updated model
                            w_locals.append(deepcopy(w_local))
                            loss_locals.append(deepcopy(loss_local))
                            writer.add_scalar(f'train_run{run}/train-loss/client{idx}', loss_local, rnd)

                        w_locals_last = deepcopy(w_locals)
                        dict_len = [len(dict_users[idx]) for idx in user_id]
                        w_glob_fl = FedAvg(w_locals, dict_len)
                        netglob.load_state_dict(deepcopy(w_glob_fl))

                        if rnd % 1 == 0:
                            logging.info(
                                "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                    run, rnd))
                            result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                                args=args)
                            acc = accuracy_score(dataset_valid.labels, result)
                            bacc = balanced_accuracy_score(dataset_valid.labels, result)
                            cm = confusion_matrix(dataset_valid.labels, result)
                            coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                            if _selection_score(bacc, args) > best_performance:
                                best_performance = _selection_score(bacc, args)
                                # save model
                                logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                                logging.info('\n')
                                torch.save(netglob.state_dict(), models_dir + f'/stage1_model_best_run{run}.pth')
                            logging.info(
                                "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                                    rnd, acc, bacc, coppa))
                            logging.info('\n')
                            logging.info(cm)
                            writer.add_scalar(f'test/coppa', coppa, rnd)
                            writer.add_scalar(f'test/acc', acc, rnd)
                            writer.add_scalar(f'test/bacc', bacc, rnd)
                            logging.info('\n')

                    #  ------------------------ client selection ------------------------
                    model_path = models_dir + f'/stage1_model_best_run{run}.pth'
                    logging.info(
                        f"********************** load model from: {model_path} **********************")
                    netglob.load_state_dict(torch.load(model_path))
                else:
                    model_path = "./legacy_checkpoints/outputs_EyePACS_0.5_10_Resnet18_iid_wi_2typenoise_baseline/FedAVG_32_3e-05_1/models/model_warm_19.pth"
                    logging.info(
                        f"********************** load model from: {model_path} **********************")
                    netglob.load_state_dict(torch.load(model_path))
                # total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                # gflops = ((total_flops / 1e9) / float(6712)) / 10 / 20
                # logging.info(f'Total train-step FLOPs = {gflops} G')
                # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                #              record_shapes=True,
                #              with_flops=True) as prof:
                loader = DataLoader(dataset=dataset_train, batch_size=32, shuffle=False, num_workers=4)
                criterion = nn.CrossEntropyLoss(reduction='none')
                local_output, loss = get_output(
                    loader, netglob.to(args.device), args, False, criterion)
                metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                num = np.zeros((args.n_clients, args.n_classes)).astype("float")
                for id in range(args.n_clients):
                    idxs = dict_users[id]
                    for idx in idxs:
                        c = dataset_train.labels[idx]
                        num[id, c] += 1
                        metrics[id, c] += loss[idx]
                metrics = _normalize_client_metrics(metrics, num)
                logging.info(metrics)

                for i in range(99):
                    gmm = GaussianMixture(n_components=2, random_state=i).fit(metrics)
                    gmm_pred = gmm.predict(metrics)
                    easy_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                    easy_noisy_clients = set(list(easy_noisy_clients))
                    ordi_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                    ordi_noisy_clients = set(list(ordi_noisy_clients))
                    for index in easy_noisy_clients:
                        vote_easy[index] += 1
                    for index in ordi_noisy_clients:
                        vote_ordi[index] += 1
                    # for index in clean_clients:
                    #     vote_clean[index] += 1
                # votes = np.array([vote_clean, vote_ordi, vote_easy])
                votes = np.array([vote_ordi, vote_easy])
                flag = np.argmax(votes, axis=0)
                # clean_clients = np.where(flag == 0)[0].tolist()
                ordi_noisy_clients = np.where(flag == 0)[0].tolist()
                easy_noisy_clients = np.where(flag == 1)[0].tolist()
                flag = flag.tolist()
                logging.info(
                    f"selected random noisy clients: {easy_noisy_clients}")
                logging.info(
                    f"selected ordinal clients: {ordi_noisy_clients}")
                # logging.info(f"selected clean clients: {clean_clients}")
                logging.info(
                    f"votes of clients: {votes}")
                # logging.info(
                #     # f"noise rate of clean group: {np.mean(np.array(clients_noise_rate)[clean_clients])},"
                #     f"noise rate of ordi group: {np.mean(np.array(clients_noise_rate)[ordi_noisy_clients])},"
                #     f"noise rate of easy group: {np.mean(np.array(clients_noise_rate)[easy_noisy_clients])}")
                # logging.info(
                #     # f"ordinal level of clean group: {np.mean(np.array(clients_ordinal_level)[clean_clients])},"
                #     f"ordinal level of ordi group: {np.mean(np.array(clients_ordinal_level)[ordi_noisy_clients])},"
                #     f"ordinal level of easy group: {np.mean(np.array(clients_ordinal_level)[easy_noisy_clients])}")
                vo = [a + b for a, b in zip(vote_ordi, vote_easy)]
                logging.info(
                    f"difficulty of clients: {[a / b if b != 0 else float('inf') for a, b in zip(vote_ordi, vo)]}")
                # ------------------------ Stage 2: ------------------------
                BACC = []
                for rnd in range(args.s1, args.end_epoch):
                    w_locals, loss_locals = [], []
                    weight_kd = get_current_consistency_weight(
                        rnd, args.begin, args.end) * args.a
                    writer.add_scalar(f'train/w_kd', weight_kd, rnd)
                    for idx in user_id:  # training over the subset
                        local = trainer_locals[idx]
                        if idx in ordi_noisy_clients:
                            w_local, loss_local = local.train_LA(
                                net=deepcopy(netglob).to(args.device), writer=writer)
                        else:
                            w_local, loss_local = local.train_FedNoRo(
                                student_net=deepcopy(netglob).to(args.device),
                                teacher_net=deepcopy(netglob).to(args.device), writer=writer, weight_kd=weight_kd)
                        # store every updated model
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        assert len(w_locals) == len(loss_locals) == idx + 1
                        writer.add_scalar(f'train_run{run}/train-loss/client{idx}', loss_local, rnd)

                    dict_len = [len(dict_users[idx]) for idx in user_id]
                    w_glob_fl = DaAgg(
                        w_locals, dict_len, ordi_noisy_clients, easy_noisy_clients)
                    # w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    # if (rnd - args.warm_epoch) % 5 == 4 and rnd != args.warm_epoch+args.cont_epoch-1:   # view choose noisy rate
                    #     # update train data
                    #     for i, idx in enumerate(range(args.num_users)):
                    #         local = trainer_locals[idx]
                    #         sim_loc, second_largest_sim, intra_dis, prototypes, prototypes_noisy = local.global_eval(rnd, net=deepcopy(netglob).to(args.device), noisy_idx=noisy_sample_idx, writer=writer, client_type=0, y_train_real=y_train_real)

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                            args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            # save model
                            logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                            logging.info('\n')
                            torch.save(netglob.state_dict(), models_dir + f'/stage2_model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                            rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')
                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')
                # total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                # gflops = ((total_flops / 1e9) / float(6712)) / 10 / 20
                # logging.info(f'Total train-step FLOPs = {gflops} G')

                # # ------------------------ Stage 1: warm up ------------------------
                # if args.warm:
                #     vote_ordi = [0] * args.n_clients
                #     vote_easy = [0] * args.n_clients
                #     metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                #     for rnd in range(args.s1):
                #         w_locals, loss_locals = [], []
                #         for idx in user_id:  # training over the subset
                #             local = trainer_locals[idx]
                #             w_local, loss_local = local.train_LA(
                #                 net=deepcopy(netglob).to(args.device), writer=writer)
                #
                #             # store every updated model
                #             w_locals.append(deepcopy(w_local))
                #             loss_locals.append(deepcopy(loss_local))
                #             writer.add_scalar(f'train_run{run}/train-loss/client{idx}', loss_local, rnd)
                #
                #         w_locals_last = deepcopy(w_locals)
                #         dict_len = [len(dict_users[idx]) for idx in user_id]
                #         w_glob_fl = FedAvg(w_locals, dict_len)
                #         netglob.load_state_dict(deepcopy(w_glob_fl))
                #
                #         if rnd % 1 == 0:
                #             logging.info(
                #                     "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                #                         run, rnd))
                #             result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                #             acc = accuracy_score(dataset_valid.labels, result)
                #             bacc = balanced_accuracy_score(dataset_valid.labels, result)
                #             cm = confusion_matrix(dataset_valid.labels, result)
                #             coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                #             if bacc > best_performance:
                #                 best_performance = bacc
                #                 # save model
                #                 logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                #                 logging.info('\n')
                #                 torch.save(netglob.state_dict(), models_dir + f'/stage1_model_best_run{run}.pth')
                #             logging.info(
                #                 "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                #                 rnd, acc, bacc, coppa))
                #             logging.info('\n')
                #             logging.info(cm)
                #             writer.add_scalar(f'test/coppa', coppa, rnd)
                #             writer.add_scalar(f'test/acc', acc, rnd)
                #             writer.add_scalar(f'test/bacc', bacc, rnd)
                #             logging.info('\n')
                #
                #     #  ------------------------ client selection ------------------------
                #     model_path = models_dir + f'/stage1_model_best_run{run}.pth'
                #     logging.info(
                #         f"********************** load model from: {model_path} **********************")
                #     netglob.load_state_dict(torch.load(model_path))
                # else:
                #     model_path = "./legacy_checkpoints/outputs_EyePACS_0.5_10_Resnet18_iid_wi_2typenoise_baseline/FedAVG_32_3e-05_1/models/model_warm_19.pth"
                #     logging.info(
                #         f"********************** load model from: {model_path} **********************")
                #     netglob.load_state_dict(torch.load(model_path))
                #
                # loader = DataLoader(dataset=dataset_train, batch_size=32, shuffle=False, num_workers=4)
                # criterion = nn.CrossEntropyLoss(reduction='none')
                # local_output, loss = get_output(
                #     loader, netglob.to(args.device), args, False, criterion)
                # metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                # num = np.zeros((args.n_clients, args.n_classes)).astype("float")
                # for id in range(args.n_clients):
                #     idxs = dict_users[id]
                #     for idx in idxs:
                #         c = dataset_train.labels[idx]
                #         num[id, c] += 1
                #         metrics[id, c] += loss[idx]
                # metrics = metrics / num
                # for i in range(metrics.shape[0]):
                #     for j in range(metrics.shape[1]):
                #         if np.isnan(metrics[i, j]):
                #             metrics[i, j] = np.nanmin(metrics[:, j])
                # for j in range(metrics.shape[1]):
                #     metrics[:, j] = (metrics[:, j] - metrics[:, j].min()) / \
                #                     (metrics[:, j].max() - metrics[:, j].min())
                # logging.info(metrics)
                #
                # for i in range(99):
                #     gmm = GaussianMixture(n_components=2, random_state=i).fit(metrics)
                #     gmm_pred = gmm.predict(metrics)
                #     easy_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                #     easy_noisy_clients = set(list(easy_noisy_clients))
                #     ordi_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                #     ordi_noisy_clients = set(list(ordi_noisy_clients))
                #     for index in easy_noisy_clients:
                #         vote_easy[index] += 1
                #     for index in ordi_noisy_clients:
                #         vote_ordi[index] += 1
                #     # for index in clean_clients:
                #     #     vote_clean[index] += 1
                # # votes = np.array([vote_clean, vote_ordi, vote_easy])
                # votes = np.array([vote_ordi, vote_easy])
                # flag = np.argmax(votes, axis=0)
                # # clean_clients = np.where(flag == 0)[0].tolist()
                # ordi_noisy_clients = np.where(flag == 0)[0].tolist()
                # easy_noisy_clients = np.where(flag == 1)[0].tolist()
                # flag = flag.tolist()
                # logging.info(
                #     f"selected random noisy clients: {easy_noisy_clients}")
                # logging.info(
                #     f"selected ordinal clients: {ordi_noisy_clients}")
                # # logging.info(f"selected clean clients: {clean_clients}")
                # logging.info(
                #     f"votes of clients: {votes}")
                # logging.info(
                #     # f"noise rate of clean group: {np.mean(np.array(clients_noise_rate)[clean_clients])},"
                #     f"noise rate of ordi group: {np.mean(np.array(clients_noise_rate)[ordi_noisy_clients])},"
                #     f"noise rate of easy group: {np.mean(np.array(clients_noise_rate)[easy_noisy_clients])}")
                # logging.info(
                #     # f"ordinal level of clean group: {np.mean(np.array(clients_ordinal_level)[clean_clients])},"
                #     f"ordinal level of ordi group: {np.mean(np.array(clients_ordinal_level)[ordi_noisy_clients])},"
                #     f"ordinal level of easy group: {np.mean(np.array(clients_ordinal_level)[easy_noisy_clients])}")
                # vo = [a + b for a, b in zip(vote_ordi, vote_easy)]
                # logging.info(
                #     f"difficulty of clients: {[a / b if b != 0 else float('inf') for a, b in zip(vote_ordi, vo)]}")
                # # ------------------------ Stage 2: ------------------------
                # BACC = []
                # for rnd in range(args.s1, args.end_epoch):
                #     w_locals, loss_locals = [], []
                #     weight_kd = get_current_consistency_weight(
                #         rnd, args.begin, args.end) * args.a
                #     writer.add_scalar(f'train/w_kd', weight_kd, rnd)
                #     for idx in user_id:  # training over the subset
                #         local = trainer_locals[idx]
                #         if idx in ordi_noisy_clients:
                #             w_local, loss_local = local.train_LA(
                #                 net=deepcopy(netglob).to(args.device), writer=writer)
                #         else:
                #             w_local, loss_local = local.train_FedNoRo(
                #                 student_net=deepcopy(netglob).to(args.device),
                #                 teacher_net=deepcopy(netglob).to(args.device), writer=writer, weight_kd=weight_kd)
                #         # store every updated model
                #         w_locals.append(deepcopy(w_local))
                #         loss_locals.append(deepcopy(loss_local))
                #         assert len(w_locals) == len(loss_locals) == idx + 1
                #         writer.add_scalar(f'train_run{run}/train-loss/client{idx}', loss_local, rnd)
                #
                #     dict_len = [len(dict_users[idx]) for idx in user_id]
                #     w_glob_fl = DaAgg(
                #         w_locals, dict_len, ordi_noisy_clients, easy_noisy_clients)
                #     # w_glob_fl = FedAvg(w_locals, dict_len)
                #     netglob.load_state_dict(deepcopy(w_glob_fl))
                #
                #     # if (rnd - args.warm_epoch) % 5 == 4 and rnd != args.warm_epoch+args.cont_epoch-1:   # view choose noisy rate
                #     #     # update train data
                #     #     for i, idx in enumerate(range(args.num_users)):
                #     #         local = trainer_locals[idx]
                #     #         sim_loc, second_largest_sim, intra_dis, prototypes, prototypes_noisy = local.global_eval(rnd, net=deepcopy(netglob).to(args.device), noisy_idx=noisy_sample_idx, writer=writer, client_type=0, y_train_real=y_train_real)
                #
                #     if rnd % 1 == 0:
                #         logging.info(
                #             "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                #                 run, rnd))
                #         result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                #         acc = accuracy_score(dataset_valid.labels, result)
                #         bacc = balanced_accuracy_score(dataset_valid.labels, result)
                #         cm = confusion_matrix(dataset_valid.labels, result)
                #         coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                #         if bacc > best_performance:
                #             best_performance = bacc
                #             # save model
                #             logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                #             logging.info('\n')
                #             torch.save(netglob.state_dict(), models_dir + f'/stage2_model_best_run{run}.pth')
                #         logging.info(
                #             "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                #         logging.info('\n')
                #         logging.info(cm)
                #         writer.add_scalar(f'test/coppa', coppa, rnd)
                #         writer.add_scalar(f'test/acc', acc, rnd)
                #         writer.add_scalar(f'test/bacc', bacc, rnd)
                #         logging.info('\n')
                #     if rnd == args.end_epoch - 1:
                #         torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'FedAVG':
                GFLOPs = 0
                # ------------------------------ stage1:warm-up ------------------------------
                for rnd in range(0, args.end_epoch):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals, loss_locals = [], []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                        #               record_shapes=True,
                        #               with_flops=True) as prof:
                        w_local, loss_local = local.train(rnd, noisy_sample_idx, net=deepcopy(netglob).to(args.device), writer=writer)
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                    #     total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                    #     gflops = ((total_flops / 1e9 )/ float(len(local.ldr_train.dataset)))
                    #     print(f'Total train-step FLOPs = {gflops} G')
                    #     GFLOPs += gflops
                    # GFLOPs = GFLOPs / args.n_clients
                    # print(f'Stage1 GFLOPs = {GFLOPs} G')
                    # GFLOPs = 0
                    w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if rnd == args.warm_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_warm_{rnd}_run{run}.pth')
                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid,
                                            args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f ********" % (rnd, acc, bacc))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'Fedtry2':
                from utils.fedtry2_diagnostics import evaluate_round, report_rss, client_lid
                import csv
                logging.info('Client diagnostics: train_ce_loss is post-update mean CE over all local '
                             'observed labels; LID uses softmax probabilities, Euclidean k<=20; '
                             'noise_distance averages only changed labels. No diagnostic GT enters training.')
                GFLOPs = 0
                entropy_sum = [0]*args.n_clients
                sim_glob = torch.eye(args.n_classes)  # First RSS uses identity correlations.
                warm_rounds = args.fedgin_warm_rounds
                rss_interval = args.fedgin_rss_interval
                if warm_rounds < 1 or rss_interval < 1:
                    raise ValueError('Fedtry2 warm-up rounds and RSS interval must be positive')
                if min(args.fedgin_scl_weight, args.fedgin_kd_weight, args.fedgin_war_weight) < 0:
                    raise ValueError('Fedtry2 loss weights must be nonnegative')
                cache_rounds = max(0, warm_rounds - rss_interval)
                logging.info('Fedtry2 RSS score=%s; history beta=%g (margin only); GMM selection unchanged',
                             args.fedgin_rss_score, args.fedgin_rss_beta)
                logging.info('Fedtry2 warm=%d RSS_interval=%d SCL=%d KD=%d WAR=%d; '
                             'weights=(%g,%g,%g)', warm_rounds, rss_interval,
                             args.fedgin_scl, args.fedgin_kd, args.fedgin_war,
                             args.fedgin_scl_weight, args.fedgin_kd_weight, args.fedgin_war_weight)
                if cache_rounds == 0:
                    for local in trainer_locals:
                        local.cache_predictions(deepcopy(netglob).to(args.device))
                # ------------------------------ stage1:warm-up ------------------------------
                for rnd in range(0, args.end_epoch):
                    logging.info(
                        "\n------------------------------> training, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals, loss_locals = [], []
                    en_round = []
                    client_diagnostics = []
                    dict_clean = [0]*args.n_clients
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        if rnd < warm_rounds:
                            # 2. 打开 profiler 并做一次完整 step（前向 + 反向）
                            # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            #              record_shapes=True,
                            #              with_flops=True) as prof:
                            #     w_local, loss_local, entropy_change, num_clean = local.train2(rnd, noisy_sample_idx, y_train_real, tea_net=deepcopy(netglob).to(args.device), stu_net=deepcopy(netglob).to(args.device), writer=writer)
                            # total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                            # gflops = ((total_flops / 1e9 )/ float(len(local.ldr_train.dataset)))
                            # print(f'Total train-step FLOPs = {gflops} G')
                            # GFLOPs += gflops
                            # w_local, loss_local, entropy_change, num_clean = local.train2(rnd, noisy_sample_idx,
                            #                                                               y_train_real,
                            #                                                               tea_net=deepcopy(netglob).to(
                            #                                                                   args.device),
                            #                                                               stu_net=deepcopy(netglob).to(
                            #                                                                   args.device),
                            #                                                               writer=writer)
                            w_local, loss_local, entropy_change, num_clean = local.train2(rnd, [],
                                                                                          y_train_real,
                                                                                          tea_net=deepcopy(netglob).to(
                                                                                              args.device),
                                                                                          stu_net=deepcopy(netglob).to(
                                                                                              args.device),
                                                                                          writer=writer)
                        else:
                            # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            #              record_shapes=True,
                            #              with_flops=True) as prof:
                            #     w_local, loss_local, entropy_change, num_clean = local.train2(rnd, noisy_sample_idx,
                            #                                                                   y_train_real,
                            #                                                                   tea_net=deepcopy(
                            #                                                                       netglob).to(
                            #                                                                       args.device),
                            #                                                                   stu_net=deepcopy(
                            #                                                                       netglob).to(
                            #                                                                       args.device),
                            #                                                                   writer=writer,
                            #                                                                   sim_mat=sim_glob
                            #                                                                   , pos_pro=prototypes_pos,
                            #                                                                   neg_pro=prototypes_neg)
                            # total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                            # gflops = ((total_flops / 1e9 )/ float(len(local.ldr_temp_train.dataset)))
                            # print(f'Total train-step FLOPs = {gflops} G')
                            # GFLOPs += gflops

                            # w_local, loss_local, entropy_change, num_clean = local.train2(rnd, noisy_sample_idx,
                            #                                                              y_train_real,
                            #                                                              tea_net=deepcopy(netglob).to(
                            #                                                                  args.device),
                            #                                                              stu_net=deepcopy(netglob).to(
                            #                                                                  args.device),
                            #                                                              writer=writer, sim_mat=sim_glob
                            #                                                              , pos_pro=prototypes_pos,
                            #                                                              neg_pro=prototypes_neg)
                            w_local, loss_local, entropy_change, num_clean = local.train2(rnd, [],
                                                                                          y_train_real,
                                                                                          tea_net=deepcopy(netglob).to(
                                                                                              args.device),
                                                                                          stu_net=deepcopy(netglob).to(
                                                                                              args.device),
                                                                                          writer=writer,
                                                                                          sim_mat=sim_glob
                                                                                          , pos_pro=prototypes_pos,
                                                                                          neg_pro=prototypes_neg)
                        entropy_sum[i] += entropy_change.item()
                        en_round.append(entropy_change.item())
                        logging.info(f'entropy{i}_after-before:{entropy_change}')
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                        dict_clean[i] = num_clean
                        diagnostic_probs = getattr(local, 'diagnostic_probabilities', None)
                        lid, lid_valid = client_lid(diagnostic_probs)
                        local.diagnostic_probabilities = None  # Do not retain/export per-sample outputs.
                        client_diagnostics.append(dict(
                            run=run, round=rnd + 1, client=i, n_samples=dict_len[i],
                            noise_rate=float(clients_noise_rate[i]),
                            mean_noise_distance=float(clients_ordinal_level[i]),
                            V=0.0, train_loss=float(loss_local),
                            train_ce_loss=float(getattr(local, 'diagnostic_ce_loss', float('nan'))),
                            LID=lid, LID_n_valid=lid_valid))
                    # logging.info(entropy_sum)
                    # GFLOPs = GFLOPs / args.n_clients
                    # print(f'Stage1 GFLOPs = {GFLOPs} G')
                    # GFLOPs = 0

                    if rnd < warm_rounds:
                        difficult_weight = torch.softmax(torch.tensor(entropy_sum), dim=0).tolist()
                        # difficult_weight = torch.softmax(torch.tensor(en_round), dim=0).tolist()
                        logging.info(difficult_weight)

                    client_csv = os.path.join(models_dir, 'client_metrics.csv')
                    new_client_csv = not os.path.exists(client_csv) or os.path.getsize(client_csv) == 0
                    with open(client_csv, 'a', encoding='utf-8', newline='') as handle:
                        csv_writer = csv.DictWriter(handle, fieldnames=list(client_diagnostics[0]))
                        if new_client_csv:
                            csv_writer.writeheader()
                        for row in client_diagnostics:
                            row['V'] = difficult_weight[row['client']]
                            csv_writer.writerow(row)
                            logging.info('CLIENT run=%d round=%d client=%d n=%d noise_rate=%.4f '
                                         'noise_distance=%.4f V=%.6f train_loss=%.6f train_CE=%.6f LID=%.6f valid_LID=%d',
                                         row['run'], row['round'], row['client'], row['n_samples'],
                                         row['noise_rate'], row['mean_noise_distance'], row['V'], row['train_loss'],
                                         row['train_ce_loss'], row['LID'], row['LID_n_valid'])

                    if rnd < warm_rounds:
                        w_glob_fl = FedAvg(w_locals, dict_len)
                    #     # warm_weight = torch.softmax(torch.tensor(en_round)*20, dim=0).tolist()
                    #     # logging.info(f'weight:{warm_weight}')
                    #     # w_glob_fl = FedAvg(w_locals, warm_weight)
                    else:
                    #     # w_glob_fl = FedAvg(w_locals, warm_weight)
                        if sum(dict_clean) > 0:
                            w_glob_fl = FedAvg(w_locals, dict_clean)
                        else:
                            logging.warning('Fedtry2 round %d: all reliable subsets empty; global model unchanged', rnd)
                            w_glob_fl = deepcopy(netglob.state_dict())
                        logging.info(f'weight:{dict_clean}')
                        # difficult_weight = torch.softmax(torch.tensor(dict_clean).float(), dim=0).tolist()
                    #     difficult_weight_list = [a * b for a, b in zip(difficult_weight, dict_clean)]   # diff*dss
                    #     w_glob_fl = FedAvg(w_locals, difficult_weight_list)
                    #     logging.info(f'weight:{difficult_weight_list}')
                    # w_glob_fl = FedAvg(w_locals, dict_len)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    # Validation selects best; test monitoring never selects a checkpoint.
                    if args.dataset == 'CG':
                        globaltest(rnd, deepcopy(netglob).to(args.device), dataset_valid, args)
                        writer.add_scalar('validation/mean_reference_macro_f1',
                                          _cg_monitor['selection_f1'], rnd + 1)
                    else:
                        val_metrics, cm = evaluate_round(
                            deepcopy(netglob).to(args.device), dataset_valid, args, rnd + 1, run, models_dir,
                            split='validation')
                        bacc = val_metrics['bacc']
                        if rnd == 0 or bacc > best_performance:
                            best_performance = _selection_score(bacc, args)
                            if args.dataset != 'CG':  # CG monitor already saved this validation improvement.
                                torch.save(netglob.state_dict(), models_dir + f'/model_best_run{run}.pth')
                        writer.add_scalar('test/bacc', bacc, rnd)
                        evaluate_round(deepcopy(netglob).to(args.device), dataset_test, args,
                                       rnd + 1, run, models_dir, split='test')

                    # Cache a warm-up reference, then compare the same slices every RSS interval.
                    if cache_rounds > 0 and rnd + 1 == cache_rounds:
                        for local in trainer_locals:
                            local.cache_predictions(deepcopy(netglob).to(args.device))
                    if rnd + 1 >= warm_rounds and (rnd + 1 - warm_rounds) % rss_interval == 0:
                        prototypes_neg = torch.zeros(args.n_classes, args.feature_dim)
                        prototypes_pos = torch.zeros(args.n_classes, args.feature_dim)
                        span = max(difficult_weight) - min(difficult_weight)
                        inverse_values = ([(max(difficult_weight) - x) / span for x in difficult_weight]
                                          if span > 1e-12 else [1.0] * len(difficult_weight))
                        for i, idx in enumerate(range(args.num_users)):  # DSS test
                            local = trainer_locals[idx]
                            # with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                            #               record_shapes=True,
                            #               with_flops=True) as prof:
                            # sim_loc, second_largest_sim, intra_dis, prototypes, prototypes_noisy = local.global_eval(
                            #     rnd,
                            #     net=deepcopy(netglob).to(
                            #         args.device),
                            #     noisy_idx=noisy_sample_idx,
                            #     writer=writer, client_type=0,
                            #     y_train_real=y_train_real, sim_glob=sim_glob)
                            sim_loc, second_largest_sim, intra_dis, prototypes, prototypes_noisy = local.global_eval(
                                rnd,
                                net=deepcopy(netglob).to(
                                    args.device),
                                noisy_idx=[],
                                writer=writer, client_type=0,
                                y_train_real=y_train_real, sim_glob=sim_glob)
                            report_rss(args, dataset_train, dict_users[idx], local.temp_idxs,
                                       rnd + 1, run, idx, models_dir, clean_labels=y_train_real)
                            print(sim_loc)
                            if i == 0:
                                sim_glob_new = difficult_weight[0] * sim_loc
                            else:
                                sim_glob_new += difficult_weight[i] * sim_loc
                            prototypes_pos += difficult_weight[i] * prototypes
                            prototypes_neg += inverse_values[i] * prototypes_noisy
                            # total_flops = sum(evt.flops for evt in prof.events() if evt.flops is not None)
                            # gflops = ((total_flops / 1e9 )/ float(len(local.ldr_train.dataset)))
                            # print(f'Total train-step FLOPs = {gflops} G')
                            # GFLOPs += gflops

                            # sim_loc, second_largest_sim, intra_dis, prototypes, prototypes_noisy = local.global_eval(
                            #     rnd,
                            #     net=deepcopy(netglob).to(
                            #         args.device),
                            #     noisy_idx=noisy_sample_idx,
                            #     writer=writer, client_type=0,
                            #     y_train_real=y_train_real, sim_glob=sim_glob)
                            # print(sim_loc)
                            # if i == 0:
                            #     sim_glob_new = difficult_weight[0] * sim_loc
                            # else:
                            #     sim_glob_new += difficult_weight[i] * sim_loc
                            # prototypes_pos += difficult_weight[i] * prototypes
                            # inverse_values = [(max(difficult_weight) - x) / (max(difficult_weight) - min(difficult_weight)) for x in difficult_weight]
                            # prototypes_neg += inverse_values[i] * prototypes_noisy
                        # GFLOPs = GFLOPs / args.n_clients
                        # print(f'Stage1 GFLOPs = {GFLOPs} G')
                        # GFLOPs = 0
                        prototypes_neg = prototypes_neg / sum(inverse_values)
                        sim_glob = deepcopy(sim_glob_new)
                        logging.info(sim_glob)

                    if rnd == args.end_epoch - 1 and args.dataset != 'CG':
                        torch.save(netglob.state_dict(), models_dir + f'/model_{rnd}_run{run}.pth')

            if args.exp == 'Fedtry':
                if args.warm:
                    # vote_ordi = [0] * args.n_clients
                    # vote_easy = [0] * args.n_clients
                    metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                    # ------------------------------ stage1:warm-up ------------------------------
                    for rnd in range(0, args.warm_epoch):
                        vote_ordi = [0] * args.n_clients
                        vote_easy = [0] * args.n_clients
                        logging.info(
                            "\n------------------------------> stage1, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                        w_locals, loss_locals = [], []
                        for i in tqdm(user_id):  # training over the subset
                            local = trainer_locals[i]
                            w_local, loss_local, d = local.train_try(rnd, net=deepcopy(netglob).to(args.device), writer=writer, noisy_idx=None, netori=deepcopy(netglob).to(
                                                                                         args.device))
                            w_locals.append(deepcopy(w_local))
                            loss_locals.append(deepcopy(loss_local))
                            writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                        w_glob_fl = FedAvg(w_locals, dict_len)
                        netglob.load_state_dict(deepcopy(w_glob_fl))

                        if rnd % 1 == 0:
                            logging.info(
                                "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                    run, rnd))
                            result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                            acc = accuracy_score(dataset_valid.labels, result)
                            bacc = balanced_accuracy_score(dataset_valid.labels, result)
                            cm = confusion_matrix(dataset_valid.labels, result)
                            coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                            if _selection_score(bacc, args) > best_performance:
                                best_performance = _selection_score(bacc, args)
                                # save model
                                logging.info(f'best bacc: {best_performance}, now bacc: {bacc}')
                                logging.info('\n')
                                torch.save(netglob.state_dict(), models_dir + f'/stage1_model_best_run{run}.pth')
                            logging.info(
                                "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (
                                rnd, acc, bacc, coppa))
                            logging.info('\n')
                            logging.info(cm)
                            writer.add_scalar(f'test/coppa', coppa, rnd)
                            writer.add_scalar(f'test/acc', acc, rnd)
                            writer.add_scalar(f'test/bacc', bacc, rnd)
                            logging.info('\n')

                        loader = DataLoader(dataset=dataset_train, batch_size=32, shuffle=False, num_workers=4)
                        criterion = nn.CrossEntropyLoss(reduction='none')
                        local_output, loss = get_output(
                            loader, netglob.to(args.device), args, False, criterion)
                        metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                        num = np.zeros((args.n_clients, args.n_classes)).astype("float")
                        for id in range(args.n_clients):
                            idxs = dict_users[id]
                            for idx in idxs:
                                c = dataset_train.labels[idx]
                                num[id, c] += 1
                                metrics[id, c] += loss[idx]
                        metrics = metrics / num
                        for i in range(metrics.shape[0]):
                            for j in range(metrics.shape[1]):
                                if np.isnan(metrics[i, j]):
                                    metrics[i, j] = np.nanmin(metrics[:, j])
                        for j in range(metrics.shape[1]):
                            metrics[:, j] = (metrics[:, j] - metrics[:, j].min()) / \
                                            (metrics[:, j].max() - metrics[:, j].min())

                        for i in range(99):
                            gmm = GaussianMixture(n_components=2, random_state=i).fit(metrics)
                            gmm_pred = gmm.predict(metrics)
                            easy_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                            easy_noisy_clients = set(list(easy_noisy_clients))
                            ordi_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                            ordi_noisy_clients = set(list(ordi_noisy_clients))
                            for index in easy_noisy_clients:
                                vote_easy[index] += 1
                            for index in ordi_noisy_clients:
                                vote_ordi[index] += 1
                            # for index in clean_clients:
                            #     vote_clean[index] += 1
                        # votes = np.array([vote_clean, vote_ordi, vote_easy])
                        votes = np.array([vote_ordi, vote_easy])
                        flag = np.argmax(votes, axis=0)
                        # clean_clients = np.where(flag == 0)[0].tolist()
                        ordi_noisy_clients = np.where(flag == 0)[0].tolist()
                        easy_noisy_clients = np.where(flag == 1)[0].tolist()
                        flag = flag.tolist()
                        logging.info(
                            f"selected random noisy clients: {easy_noisy_clients}")
                        logging.info(
                            f"selected ordinal clients: {ordi_noisy_clients}")
                        # logging.info(f"selected clean clients: {clean_clients}")
                        logging.info(
                            f"votes of clients: {votes}")
                        logging.info(
                            # f"noise rate of clean group: {np.mean(np.array(clients_noise_rate)[clean_clients])},"
                                     f"noise rate of ordi group: {np.mean(np.array(clients_noise_rate)[ordi_noisy_clients])},"
                                     f"noise rate of easy group: {np.mean(np.array(clients_noise_rate)[easy_noisy_clients])}")
                        logging.info(
                            # f"ordinal level of clean group: {np.mean(np.array(clients_ordinal_level)[clean_clients])},"
                            f"ordinal level of ordi group: {np.mean(np.array(clients_ordinal_level)[ordi_noisy_clients])},"
                            f"ordinal level of easy group: {np.mean(np.array(clients_ordinal_level)[easy_noisy_clients])}")
                        vo = [a + b for a, b in zip(vote_ordi, vote_easy)]
                        logging.info(
                            f"difficulty of clients: {[a / b if b != 0 else float('inf') for a, b in zip(vote_ordi, vo)]}")

                else:
                    netglob.load_state_dict(torch.load(
                        "./legacy_checkpoints/Adience_0.5_30_Resnet18_baseline_new_noise/Fedtry_32_0.0001_1_DSS/models/stage1_model_best_run0.pth"
                        ))
                    rnd = args.warm_epoch-1

                    loader = DataLoader(dataset=dataset_train, batch_size=32, shuffle=False, num_workers=4)
                    criterion = nn.CrossEntropyLoss(reduction='none')
                    local_output, loss = get_output(
                        loader, netglob.to(args.device), args, False, criterion)
                    metrics = np.zeros((args.n_clients, args.n_classes)).astype("float")
                    num = np.zeros((args.n_clients, args.n_classes)).astype("float")
                    for id in range(args.n_clients):
                        idxs = dict_users[id]
                        for idx in idxs:
                            c = dataset_train.labels[idx]
                            num[id, c] += 1
                            metrics[id, c] += loss[idx]
                    metrics = metrics / num
                    for i in range(metrics.shape[0]):
                        for j in range(metrics.shape[1]):
                            if np.isnan(metrics[i, j]):
                                metrics[i, j] = np.nanmin(metrics[:, j])
                    for j in range(metrics.shape[1]):
                        metrics[:, j] = (metrics[:, j] - metrics[:, j].min()) / \
                                        (metrics[:, j].max() - metrics[:, j].min())

                    vote_clean = [0] * args.n_clients
                    vote_ordi = [0] * args.n_clients
                    vote_easy = [0] * args.n_clients
                    for i in range(99):
                        gmm = GaussianMixture(n_components=2, random_state=i).fit(metrics)
                        gmm_pred = gmm.predict(metrics)
                        easy_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                        easy_noisy_clients = set(list(easy_noisy_clients))
                        ordi_noisy_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                        ordi_noisy_clients = set(list(ordi_noisy_clients))
                        # clean_clients = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                        # clean_clients = set(list(clean_clients))
                        for index in easy_noisy_clients:
                            vote_easy[index] += 1
                        for index in ordi_noisy_clients:
                            vote_ordi[index] += 1
                        # for index in clean_clients:
                        #     vote_clean[index] += 1
                    # votes = np.array([vote_clean, vote_ordi, vote_easy])
                    votes = np.array([vote_ordi, vote_easy])
                    flag = np.argmax(votes, axis=0)
                    # clean_clients = np.where(flag == 0)[0].tolist()
                    ordi_noisy_clients = np.where(flag == 0)[0].tolist()
                    easy_noisy_clients = np.where(flag == 1)[0].tolist()
                    flag = flag.tolist()
                    logging.info(
                        f"selected random noisy clients: {easy_noisy_clients}")
                    logging.info(
                        f"selected ordinal clients: {ordi_noisy_clients}")
                    # logging.info(f"selected clean clients: {clean_clients}")
                    logging.info(
                        f"votes of clients: {votes}")
                    logging.info(
                        # f"noise rate of clean group: {np.mean(np.array(clients_noise_rate)[clean_clients])},"
                                 f"noise rate of ordi group: {np.mean(np.array(clients_noise_rate)[ordi_noisy_clients])},"
                                 f"noise rate of easy group: {np.mean(np.array(clients_noise_rate)[easy_noisy_clients])}")
                    logging.info(
                        # f"ordinal level of clean group: {np.mean(np.array(clients_ordinal_level)[clean_clients])},"
                        f"ordinal level of ordi group: {np.mean(np.array(clients_ordinal_level)[ordi_noisy_clients])},"
                        f"ordinal level of easy group: {np.mean(np.array(clients_ordinal_level)[easy_noisy_clients])}")

                count = 0
                prototypes_ordi_noisy = torch.zeros(args.n_classes, 512)
                prototypes_rand_clean = torch.zeros(args.n_classes, 512)
                for i, idx in enumerate(range(args.num_users)):
                    local = trainer_locals[idx]
                    sim_loc, second_largest_sim, intra_dis, prototypes, prototypes_noisy = local.global_eval(rnd,
                                                                                      net=deepcopy(netglob).to(
                                                                                          args.device),
                                                                                      noisy_idx=noisy_sample_idx,
                                                                                      writer=writer, client_type=flag[idx],
                                                                                      y_train_real=y_train_real)
                    if i == 0:
                        sim_glob = sim_loc
                    else:
                        sim_glob = sim_glob + sim_loc
                    if idx in ordi_noisy_clients:
                        prototypes_ordi_noisy += prototypes_noisy
                    if idx in easy_noisy_clients:
                        prototypes_rand_clean += prototypes
                prototypes_ordi_noisy = prototypes_ordi_noisy / len(ordi_noisy_clients)  # Negative proto
                prototypes_rand_clean = prototypes_rand_clean / len(easy_noisy_clients)  # Positive proto
                sim_glob = sim_glob / args.num_users  # avg_proto_sim
                logging.info(sim_glob)

                # ------------------------------ stage2:random_client_correct+clean_contrastive_learning ------------------------------
                for rnd in range(args.warm_epoch, args.warm_epoch+args.cont_epoch):
                    dict_clean = dict_len
                    logging.info(
                        "\n------------------------------> stage2, run: %d, round: %d <------------------------------" % (
                            run, rnd))
                    w_locals, loss_locals = [], []
                    for i in tqdm(user_id):  # training over the subset
                        local = trainer_locals[i]
                        # if i in clean_clients:  # contrastive_learning
                        #     w_local, loss_local, d, num_clean = local.PL_train(rnd, net=deepcopy(netglob).to(args.device),
                        #                                              writer=writer,
                        #                                              netori=deepcopy(netglob).to(
                        #                                                  args.device), type='normal', client_type=flag[i], sim_mat=sim_glob, pos_pro=prototypes_rand_clean, neg_pro=prototypes_ordi_noisy)
                        #     dict_clean[i] = num_clean
                        # elif i in ordi_noisy_clients:
                        #     w_local, loss_local, d, num_clean = local.NL_train(rnd, net=deepcopy(netglob).to(args.device),
                        #                                               writer=writer,
                        #                                               netori=deepcopy(netglob).to(
                        #                                                   args.device), type='sel', client_type=flag[i], sim_mat=sim_glob, new=True)
                        #     dict_clean[i] = num_clean
                        # elif i in easy_noisy_clients:
                        #     w_local, loss_local, d, num_clean = local.PL_train(rnd,
                        #                                                        net=deepcopy(netglob).to(args.device),
                        #                                                        writer=writer,
                        #                                                        netori=deepcopy(netglob).to(
                        #                                                            args.device), type='sel', client_type=flag[i], sim_mat=sim_glob)
                        if i in ordi_noisy_clients:  # contrastive_learning
                            # w_local, loss_local, num_clean = local.train(rnd, net=deepcopy(netglob).to(args.device), writer=writer)
                            w_local, loss_local, d, num_clean = local.PL_train(rnd, net=deepcopy(netglob).to(args.device),
                                                                     writer=writer,
                                                                     netori=deepcopy(netglob).to(
                                                                         args.device), type='sel', client_type=1, sim_mat=sim_glob, pos_pro=prototypes_rand_clean, neg_pro=prototypes_ordi_noisy)
                            # w_local, loss_local, d, num_clean = local.NL_train(rnd,
                            #                                                    net=deepcopy(netglob).to(args.device),
                            #                                                    writer=writer,
                            #                                                    netori=deepcopy(netglob).to(args.device),
                            #                                                    type='sel', client_type=flag[i],
                            #                                                    sim_mat=sim_glob, new=True)
                            dict_clean[i] = num_clean
                        elif i in easy_noisy_clients:
                            # w_local, loss_local, num_clean = local.train(rnd, net=deepcopy(netglob).to(args.device),
                            #                                              writer=writer)
                            w_local, loss_local, d, num_clean = local.PL_train(rnd, # scl
                                                                               net=deepcopy(netglob).to(args.device),
                                                                               writer=writer,
                                                                               netori=deepcopy(netglob).to(
                                                                                   args.device), type='sel', client_type=flag[i], sim_mat=sim_glob)
                            # w_local, loss_local, d, num_clean = local.NL_train(rnd,
                            #                                                    net=deepcopy(netglob).to(args.device),
                            #                                                    writer=writer,
                            #                                                    netori=deepcopy(netglob).to(args.device),
                            #                                                    type='sel', client_type=flag[i],
                            #                                                    sim_mat=sim_glob, new=True)
                            dict_clean[i] = num_clean
                        w_locals.append(deepcopy(w_local))
                        loss_locals.append(deepcopy(loss_local))
                        writer.add_scalar(f'train_run{run}/train-loss/client{i}', loss_local, rnd)
                    print(dict_clean)
                    w_glob_fl = FedAvg(w_locals, dict_clean)
                    netglob.load_state_dict(deepcopy(w_glob_fl))

                    if (rnd - args.warm_epoch) % 5 == 4 and rnd != args.warm_epoch+args.cont_epoch-1:   # global aggregation parameter update
                        prototypes_ordi_noisy = torch.zeros(args.n_classes, 512)
                        prototypes_rand_clean = torch.zeros(args.n_classes, 512)
                        # update train data
                        for i, idx in enumerate(range(args.num_users)):
                            local = trainer_locals[idx]
                            sim_loc, second_largest_sim, intra_dis, prototypes, prototypes_noisy = local.global_eval(rnd, net=deepcopy(netglob).to(args.device), noisy_idx=noisy_sample_idx, writer=writer, client_type=flag[idx], y_train_real=y_train_real)
                            if i == 0:
                                sim_glob = sim_loc
                            else:
                                sim_glob = sim_glob + sim_loc
                            if idx in ordi_noisy_clients:
                                prototypes_ordi_noisy += prototypes_noisy
                            if idx in easy_noisy_clients:
                                prototypes_rand_clean += prototypes
                        prototypes_ordi_noisy = prototypes_ordi_noisy / len(ordi_noisy_clients)  # Negative proto
                        prototypes_rand_clean = prototypes_rand_clean / len(easy_noisy_clients)  # Positive proto
                        sim_glob = sim_glob / args.num_users
                        logging.info(sim_glob)

                    if rnd % 1 == 0:
                        logging.info(
                            "\n------------------------------> val, run: %d, round: %d <------------------------------" % (
                                run, rnd))
                        result = globaltest(rnd, deepcopy(netglob).to(args.device), test_dataset=dataset_valid, args=args)
                        acc = accuracy_score(dataset_valid.labels, result)
                        bacc = balanced_accuracy_score(dataset_valid.labels, result)
                        cm = confusion_matrix(dataset_valid.labels, result)
                        coppa = cohen_kappa_score(dataset_valid.labels, result, weights='quadratic')
                        if _selection_score(bacc, args) > best_performance:
                            best_performance = _selection_score(bacc, args)
                            torch.save(netglob.state_dict(), models_dir + f'/model_ordinal_best_run{run}.pth')
                            netglob.load_state_dict(deepcopy(w_glob_fl))
                        logging.info(
                            "******** round: %d, acc: %.4f, bacc: %.4f, coppa: %.4f********" % (rnd, acc, bacc, coppa))
                        logging.info('\n')
                        logging.info(cm)
                        writer.add_scalar(f'test/coppa', coppa, rnd)
                        writer.add_scalar(f'test/acc', acc, rnd)
                        writer.add_scalar(f'test/bacc', bacc, rnd)
                        logging.info('\n')
                    if rnd == 499:
                        torch.save(netglob.state_dict(), models_dir + f'/model_{499}ep_run{run}.pth')
            torch.cuda.empty_cache()

            if args.dataset == 'CG':
                torch.save(netglob.state_dict(), os.path.join(models_dir, f'model_last_run{run}.pth'))
                logging.info('CG saved best four-reference validation F1 and last-round models in %s', models_dir)

    else:   # test
        logging.info("\n------------------------------> testing <------------------------------")
        netglob = build_model(args)
        # netglob.fc = CoralLayer(size_in=512, num_classes=args.n_classes)
        # netglob = vit_b_16(weights=vit_b_16)
        # netglob.heads.head = nn.Linear(netglob.heads.head.in_features, args.n_classes)
        # netglob.load_state_dict(torch.load("./legacy_checkpoints/LIMUC_10_1_Resnet18_CVPR_IN_FedAVG_1_0.6/FedAVG_32_0.0001_1/models/model_warm_19_run0.pth"))
        netglob.load_state_dict(torch.load(
            args.checkpoint, map_location=args.device))
        # netglob.load_state_dict(torch.load(
        #     "./legacy_checkpoints/LIMUC_10_1_Resnet18_CVPR_Clean/FedAVG_32_0.0001_1/models/model_warm_19_run0.pth"))
        result = globaltest(1, deepcopy(netglob).to(args.device), test_dataset=dataset_test, args=args)


        def to_numpy_labels(values):
            # Accept lists, NumPy arrays, and CPU/GPU PyTorch tensors.
            if hasattr(values, "detach"):
                values = values.detach().cpu().numpy()

            values = np.asarray(values)

            # Allow labels with shape [N, 1].
            if values.ndim == 2 and values.shape[1] == 1:
                values = values[:, 0]

            if values.ndim != 1 or values.size == 0:
                raise ValueError(
                    "Expected nonempty class labels with shape [N] or [N, 1]. "
                    "Do not pass probabilities, logits, or one-hot labels."
                )

            return values


        y_true = to_numpy_labels(dataset_test.labels)
        y_pred = to_numpy_labels(result)

        if y_true.shape != y_pred.shape:
            raise ValueError("y_true and y_pred must have the same length.")

        # =========================================================
        # Original metrics: keep their definitions unchanged.
        # =========================================================

        coppa = cohen_kappa_score(y_true, y_pred, weights="quadratic")
        acc = accuracy_score(y_true, y_pred)
        bacc = balanced_accuracy_score(y_true, y_pred)
        cm = confusion_matrix(y_true, y_pred)

        MacroMAE, MicroMAE = MAE(dataset_test.labels, result, args)

        # =========================================================
        # New metrics: macro-averaged one-vs-rest ACC and BACC.
        # =========================================================

        # Infer all labels appearing in the test labels or predictions.
        classes = np.unique(np.concatenate([y_true, y_pred]))

        # For formal comparisons, you can explicitly use the complete class list:
        # classes = np.array([0, 1, 2, 3, 4])

        if len(classes) < 2:
            raise ValueError("OvR evaluation requires at least two classes.")

        if not (
                np.isin(y_true, classes).all()
                and np.isin(y_pred, classes).all()
        ):
            raise ValueError("classes must include all true and predicted labels.")

        # Shape: [num_classes, 2, 2].
        # Each matrix uses the following arrangement:
        # [[TN, FP],
        #  [FN, TP]]
        ovr_cm = multilabel_confusion_matrix(
            y_true,
            y_pred,
            labels=classes,
        ).astype(np.float64)

        TN = ovr_cm[:, 0, 0]
        FP = ovr_cm[:, 0, 1]
        FN = ovr_cm[:, 1, 0]
        TP = ovr_cm[:, 1, 1]

        # A binary BACC requires positive and negative ground-truth samples.
        invalid = ((TP + FN) == 0) | ((TN + FP) == 0)

        if np.any(invalid):
            raise ValueError(
                "OvR BACC is undefined for classes without positive or negative "
                f"test samples: {classes[invalid].tolist()}. "
                "Check the test-set class coverage."
            )

        # Binary metrics for each class vs. all remaining classes.
        acc_per_class = (TP + TN) / (TP + TN + FP + FN)

        sensitivity_per_class = TP / (TP + FN)
        specificity_per_class = TN / (TN + FP)

        bacc_per_class = (
                                 sensitivity_per_class + specificity_per_class
                         ) / 2.0

        # Macro average: each class has equal weight.
        acc_ovr = float(np.mean(acc_per_class))
        bacc_ovr = float(np.mean(bacc_per_class))

        # =========================================================
        # Print results.
        # All stored scores remain in [0, 1].
        # Multiply by 100 only when displaying percentages.
        # =========================================================

        print(f"Original ACC:  {acc * 100:.2f}%")
        print(f"Original BACC: {bacc * 100:.2f}%")
        print(f"Macro-OvR ACC:  {acc_ovr * 100:.2f}%")
        print(f"Macro-OvR BACC: {bacc_ovr * 100:.2f}%")

        print("\nPer-class OvR results:")
        for i, cls in enumerate(classes):
            print(
                f"Class {cls} vs. Rest | "
                f"ACC={acc_per_class[i] * 100:.2f}% | "
                f"BACC={bacc_per_class[i] * 100:.2f}% | "
                f"Sensitivity={sensitivity_per_class[i] * 100:.2f}% | "
                f"Specificity={specificity_per_class[i] * 100:.2f}%"
            )

        # from sklearn.metrics import cohen_kappa_score
        # coppa = cohen_kappa_score(dataset_test.labels, result, weights='quadratic')
        # acc = accuracy_score(dataset_test.labels, result)
        # bacc = balanced_accuracy_score(dataset_test.labels, result)
        # cm = confusion_matrix(dataset_test.labels, result)
        # MacroMAE, MicroMAE = MAE(dataset_test.labels, result, args)
        # logging.info(
        #     "******** acc: %.4f, bacc: %.4f, MacroMAE: %.4f, MicroMAE: %.4f, coppa: %.4f ********" % (acc, bacc, MacroMAE, MicroMAE, coppa))
        # logging.info('\n')
        # logging.info(cm)
        # fig, ax2 = plt.subplots(1, 1, sharex=False, sharey=True)
        # im = ax2.imshow(cm, cmap=plt.cm.hot_r)
        # ax2.set_yticks([])
        # ax2.set_xticks([])
        # divider = make_axes_locatable(ax2)
        # cax = divider.append_axes("right", size="5%", pad=0.3)
        # plt.colorbar(im, cax=cax)
        # plt.show()

        # EyePACS
        # result = globaltest(1, deepcopy(netglob).to(args.device), test_dataset=dataset_test, args=args)
        # acc = accuracy_score(dataset_test.labels, result)
        # bacc = balanced_accuracy_score(dataset_test.labels, result)
        # cm = confusion_matrix(dataset_test.labels, result)
        # logging.info(
        #     "******** acc: %.4f, bacc: %.4f ********" % (acc, bacc))
        # logging.info('\n')
        # logging.info(cm)
    torch.cuda.empty_cache()
