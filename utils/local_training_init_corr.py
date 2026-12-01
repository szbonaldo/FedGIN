import logging
import random
from copy import deepcopy, copy
from math import ceil
import torch.distributions as dist
import numpy as np
from geomloss import SamplesLoss
import torch
import torch.optim
import torch.nn as nn
from info_nce import InfoNCE
from scipy.spatial import Delaunay, ConvexHull
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.mixture import GaussianMixture
from sklearn.neighbors import LocalOutlierFactor
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from torchvision.transforms import transforms
# from visualizer import get_local
from supcon import SupConLoss
from utils.evaluations import feature_visual
from utils.losses import TruncatedLoss, SCELoss, elr_loss, NegEntropy, SemiLoss
from utils.utils import LA_KD, model_dist, cosine_similarity_matrix, coef, calculate_cosine_similarity, mixup, \
    compute_tensor_c
from torch.cuda.amp import autocast as autocast


def adjust_learning_rate(optimizer, epoch, max_epoch, init_lr, power=0.9):
    for param_group in optimizer.param_groups:
        param_group['lr'] = round(init_lr * np.power(1-(epoch) / max_epoch, power), 8)


def globaltest(net, test_dataset, args):
    net.eval()
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    pred = np.array([])
    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(args.device)
            labels = labels.to(args.device)
            outputs = net(images)
            _, predicted = torch.max(outputs.data, 1)
            pred = np.concatenate([pred, predicted.detach().cpu().numpy()], axis=0)
    return pred


def _dataset_sample(dataset, index, num_classes=None):
    """Read one augmentation and use mutable targets after local relabeling."""
    sample = dataset[index]
    image, label = ((sample['image'], sample['target']) if isinstance(sample, dict)
                    else (sample[0], sample[1]))
    if hasattr(dataset, 'targets'):
        label = dataset.targets[index]
    label = torch.as_tensor(label)
    if label.ndim == 0:
        if num_classes is None:
            targets = np.asarray(dataset.targets)
            num_classes = targets.shape[1] if targets.ndim == 2 else len(dataset.classes)
        label = F.one_hot(label.long(), num_classes=num_classes)
    return image, label.float()


class DatasetSplit(Dataset):
    def __init__(self, args, dataset, idxs, name=None, mode='one'):
        self.dataset = dataset
        self.idxs = list(idxs)
        self.mode = mode
        self.name = name
        self.args = args

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        index = self.idxs[item]
        image, label = _dataset_sample(self.dataset, index, self.args.n_classes)
        if self.mode == 'one':
            return index, image, label
        if self.mode == 'two':
            image2, _ = _dataset_sample(self.dataset, index, self.args.n_classes)
            return index, image, image2, label
        raise ValueError('Unknown DatasetSplit mode: %s' % self.mode)

    def get_num_of_each_class(self, args):
        class_sum = np.array([0] * args.n_classes)
        for idx in self.idxs:
            label = self.dataset.labels[idx]
            class_sum[label] += 1
        return class_sum.tolist()


class dm_DatasetSplit(Dataset):
    def __init__(self, dataset, idxs, prob, mode):
        self.dataset = dataset
        self.idxs = list(idxs)
        self.prob = prob
        self.mode = mode

    def __len__(self):
        return len(self.idxs)

    def __getitem__(self, item):
        image1, label1 = _dataset_sample(self.dataset, self.idxs[item])
        image2, _ = _dataset_sample(self.dataset, self.idxs[item])
        if self.mode == 'labeled':
            return image1, image2, label1, self.prob[item]
        elif self.mode == 'unlabeled':
            return image1, image2

    def get_num_of_each_class(self, args):
        class_sum = np.array([0] * args.n_classes)
        for idx in self.idxs:
            label = self.dataset.labels[idx]
            class_sum[label] += 1
        return class_sum.tolist()


class LogitAdjust(nn.Module):
    def __init__(self, cls_num_list, tau=1, weight=None):
        super(LogitAdjust, self).__init__()
        cls_num_list = torch.as_tensor(cls_num_list, dtype=torch.float32)
        cls_p_list = cls_num_list / cls_num_list.sum()
        m_list = tau * torch.log(cls_p_list + 1e-8)
        self.register_buffer('m_list', m_list.view(1, -1))
        self.weight = weight
        # print(cls_num_list)
        # print(cls_p_list)
        # print(self.m_list)
    def forward(self, x, target, redu=None):
        x_m = x + self.m_list.to(x.device)
        if redu is not None:
            # print('ok')
            return F.cross_entropy(x_m, target, weight=self.weight, reduction='none')
        # print(x_m, target)
        return F.cross_entropy(x_m, target, weight=self.weight)

class LocalUpdate(object):
    def __init__(self, args, id, dataset, idxs, name=None):
        self.name = name
        self.dataset = dataset
        self.args = args
        self.id = id
        self.idxs = list(idxs)
        if not self.idxs:
            raise ValueError("Client %s has no training samples" % id)
        self.local_dataset = DatasetSplit(args, dataset, idxs, self.name)
        self.class_num_list = self.local_dataset.get_num_of_each_class(self.args)
        logging.info(
            f'client{id} each class num: {self.class_num_list}, total: {len(self.local_dataset)}')
        self.ldr_train = DataLoader(
            self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
        self.ldr_train_unshuffle = DataLoader(
            self.local_dataset, batch_size=self.args.batch_size, shuffle=False, num_workers=getattr(self.args, 'num_workers', 4))
        self.epoch = 0
        self.iter_num = 0
        self.lr = self.args.base_lr
        self.weight = torch.nn.Parameter(data=torch.ones(len(dataset.targets), 1), requires_grad=False)    # GCE
        self.elrloss = elr_loss(num_examp=len(dataset.targets), num_classes=self.args.n_classes)
        self.losses = torch.zeros(len(dataset.targets))
        self.pj = torch.tensor([1/args.n_classes]*args.n_classes)   # FedDiv init cach p
        self.t_w = 40   #LSR-warm
        self.CE = nn.CrossEntropyLoss(reduction='none')
        self.sample_diff = [0]*len(dataset)
        self.corr = 0
        self.Ni_real = np.empty(self.args.n_classes, dtype=object)
        self.Ni_probs = np.empty(self.args.n_classes, dtype=object)

    def pencil_loss(self, outputs, labels_update, labels):
        alpha_pencil = 1.0
        beta_pencil = 0.2
        pred = F.softmax(outputs, dim=1)
        Lo = -torch.mean(F.log_softmax(labels_update, dim=1)[torch.arange(labels_update.shape[0]).to(torch.long), torch.argmax(labels, dim=1).to(torch.long)])
        Le = -torch.mean(torch.sum(F.log_softmax(outputs, dim=1) * pred, dim=1))
        Lc = -torch.mean(torch.sum(F.log_softmax(labels_update, dim=1) * pred, dim=1)) - Le
        loss_total = Lc/self.args.n_classes + alpha_pencil * Lo + beta_pencil * Le/self.args.n_classes  # 0.1,0.01,0.1
        print(f"lc: {Lc},  le: {Le}, lo: {Lo}")
        return loss_total

    def label_updating(self, labels_grad, soft_labels):
        lamda = 1000
        soft_labels = soft_labels - lamda * labels_grad
        return soft_labels

    def train_FedELC(self, student_net, teacher_net, writer, weight_kd):
        K = 10
        idx_real = []
        student_net.train()
        teacher_net.eval()
        # set the optimizer
        self.optimizer = torch.optim.Adam(
            student_net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # TODO: 遍历一遍dataset，用遍历所得到的labels，去初始化self.label_update中对应的样本
        for j, (img_idx, images, labels) in enumerate(self.ldr_train):
            idx_real.extend(img_idx.tolist())
            images, labels = images.to(self.args.device), labels.to(self.args.device)
            with torch.no_grad():
                teacher_feat, teacher_output = teacher_net(images)
                soft_label = torch.softmax(teacher_output, dim=1) * K
                soft_label = soft_label.to('cpu')
            if j == 0:
                soft_labels = deepcopy(soft_label)  # trainable y
            else:
                soft_labels = torch.cat((soft_labels, soft_label), dim=0)
        # TODO: To begin the local training
        for epoch in range(5):
            self.epoch = epoch
            batch_loss = []
            labels_grad = torch.zeros(len(self.idxs), self.args.n_classes, dtype=torch.float32)  # same idx with init
            for j, (img_idx, images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                student_net.zero_grad()
                with autocast():
                    feat, logits = student_net(images)
                # TODO: support fedELC implementation, labels can be noisy
                indexss = [idx_real.index(item) for item in img_idx.tolist() if item in idx_real]
                labels_update = soft_labels[indexss, :].to(self.args.device)
                labels_update.requires_grad_()
                # labels_update = torch.autograd.Variable(labels_update,requires_grad = True)
                loss = self.pencil_loss(logits, labels_update, labels)
                print(loss)
                self.optimizer.zero_grad()
                loss.backward()
                # labels_update_grad = torch.clamp(labels_update.grad, min=1e-5, max=1)
                labels_grad[indexss] = labels_update.grad.cpu().detach()  # .numpy()
                labels_update = labels_update.to('cpu')
                del labels_update
                self.optimizer.step()
                batch_loss.append(loss.item())
            soft_labels = self.label_updating(labels_grad, soft_labels)
        student_net = student_net.to('cpu')
        teacher_net = teacher_net.to('cpu')
        torch.cuda.empty_cache()
        return student_net.state_dict()

    def set_expertise(self, net, ldr_eval, total):
        ldr = DataLoader(ldr_eval, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
        net.eval()
        correct = 0
        with torch.no_grad():
            for idx, images, labels in ldr:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                tags = torch.argmax(labels, dim=1).to(self.args.device)
                _, logits = net(images)
                y_pred = logits.data.max(1, keepdim=True)[1]
                correct += y_pred.eq(tags.data.view_as(y_pred)).float().sum().item()
            expertise = correct / total
        logging.info(f'expertise{expertise}')
        self.expertise = expertise

    def set_arbitrary_output(self, net, gaussian_noise):
        _, arbitrary_output = net(gaussian_noise.to(self.args.device))
        self.arbitrary_output = arbitrary_output

    def fit_gmm(self, net, ldr_eval):
        ldr = DataLoader(ldr_eval, batch_size=self.args.batch_size, shuffle=False, num_workers=getattr(self.args, 'num_workers', 4))
        losses = []
        net.eval()
        with torch.no_grad():
            for idx, images, labels in ldr:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = self.CE(logits, labels)
                losses.append(loss)
        losses = torch.cat(losses).cpu().numpy()
        losses = (losses - losses.min()) / max(float(losses.max() - losses.min()), 1e-12)
        if len(losses) < 2:
            return np.ones(len(losses), dtype=float)
        input_loss = losses.reshape(-1, 1)
        gmm = GaussianMixture(n_components=2, max_iter=100, tol=1e-2, reg_covar=5e-4)
        gmm.fit(input_loss)
        prob = gmm.predict_proba(input_loss)
        prob = prob[:, gmm.means_.argmin()]
        return prob

    def get_clean_idx(self, prob):
        threshold = 0.5
        pred = (prob > threshold)
        pred_clean_idx = pred.nonzero()[0]
        pred_clean_idx = np.array(self.idxs, dtype=int)[pred_clean_idx]
        pred_noisy_idx = (1 - pred).nonzero()[0]
        pred_noisy_idx = np.array(self.idxs, dtype=int)[pred_noisy_idx]

        if len(pred_clean_idx) == 0:
            pred_clean_idx = pred_noisy_idx
            pred_noisy_idx = np.array([])

        return pred_clean_idx, pred_noisy_idx

    def finetune_head(self, neighbor_list, pred_clean_idx):
        criterion = nn.CrossEntropyLoss()
        loader = DataLoader(
            DatasetSplit(self.args, self.dataset, pred_clean_idx),
            batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4)
        )
        optimizer_list = []
        for neighbor_net in neighbor_list:
            neighbor_net.train()
            head_names = ('fc', 'classifier', 'last_linear', '_fc', 'linear', 'heads')
            head_params = [p for name, p in neighbor_net.named_parameters()
                           if name.split('.')[0] in head_names]
            head_ids = {id(p) for p in head_params}
            body_params = [p for p in neighbor_net.parameters() if id(p) not in head_ids]
            if not head_params:
                raise ValueError('FedRN cannot locate the classifier head')
            optimizer = torch.optim.SGD([
                {'params': head_params, 'lr': self.lr,
                 'momentum': 0.5,
                 'weight_decay': 5e-4},
                {'params': body_params, 'lr': 0.0},
            ])
            optimizer_list.append(optimizer)
        for idx, images, labels in loader:
            images, labels = images.to(self.args.device), labels.to(self.args.device)
            for neighbor_net, optimizer in zip(neighbor_list, optimizer_list):
                neighbor_net.zero_grad()
                _, logits = neighbor_net(images)
                loss = criterion(logits, labels)
                loss.backward()
                optimizer.step()
        return neighbor_list

    def train_RN_phase1(self, net, gaussian_noise, deval): # warm-up
        logging.info(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        total = len(deval.labels)
        ldr_eval = DatasetSplit(self.args, deval, list(range(total)))
        net.train()
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        epoch_loss = []
        criterion = nn.CrossEntropyLoss()
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            for idx, images, labels in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        self.set_expertise(net, ldr_eval, total)
        self.set_arbitrary_output(net, gaussian_noise)
        self.net1 = deepcopy(net)
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean()

    def train_RN_phase2(self, net, prev_score, neighbor_list, neighbor_score_list, deval, gaussian_noise):
        logging.info(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        # Prev fit GMM & get clean idx
        prob = self.fit_gmm(self.net1, self.local_dataset)
        pred_clean_idx, pred_noisy_idx = self.get_clean_idx(prob)

        prob_list = [prob]
        neighbor_list = self.finetune_head(neighbor_list, pred_clean_idx)
        for neighbor_net in neighbor_list:
            neighbor_prob = self.fit_gmm(neighbor_net, self.local_dataset)
            prob_list.append(neighbor_prob)

        # Scores
        score_list = [prev_score] + neighbor_score_list
        score_list = [score / sum(score_list) for score in score_list]

        # Get final prob
        final_prob = np.zeros(len(prob))
        for prob, score in zip(prob_list, score_list):
            final_prob = np.add(final_prob, np.multiply(prob, score))
        # Get final clean idx
        final_clean_idx, final_noisy_idx = self.get_clean_idx(final_prob)

        # Update loader with final clean idxs
        self.ldr_train = DataLoader(DatasetSplit(self.args, self.dataset, final_clean_idx), batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
        # local training
        w, loss = self.train_RN_phase1(net, gaussian_noise, deval)
        return w, loss, len(final_clean_idx)

    def js(self, p_output, q_output):
        """
        :param predict: model prediction for original data
        :param target: model prediction for mildly augmented data
        :return: loss
        """
        KLDivLoss = nn.KLDivLoss(reduction='mean')
        log_mean_output = ((p_output + q_output) / 2).log()
        return (KLDivLoss(log_mean_output, p_output) + KLDivLoss(log_mean_output, q_output)) / 2

    def train_LSR(self, rnd, net, writer):
        gamma = 0.3
        self.local_dataset = DatasetSplit(self.args, self.dataset, self.idxs, mode='two')
        self.ldr_train = DataLoader(self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # train and update
        epoch_loss = []
        criterion = nn.CrossEntropyLoss()
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            net.train()
            for idx, images, images2, labels in self.ldr_train:
                images, images2, labels = images.to(self.args.device), images2.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                _, logits2 = net(images2)
                mix_1 = np.random.beta(1, 1)
                mix_2 = 1 - mix_1
                # to further conduct self distillation, *3 means the temperature T_d is 1/3
                output1, output2 = torch.softmax(logits * 3, dim=1), torch.softmax(logits2 * 3, dim=1)
                # for training stability to conduct clamping to avoid exploding gradients, which is also used in Symmetric CE, ICCV 2019
                output1, output2 = torch.clamp(output1, min=1e-6, max=1.0), torch.clamp(output2, min=1e-6, max=1.0)
                # to mix up the two predictions
                p = torch.softmax(logits, dim=1) * mix_1 + torch.softmax(logits2, dim=1) * mix_2
                # to get sharpened prediction p_s
                pt = p ** (2)
                # normalize the prediction
                pred_mix = pt / pt.sum(dim=1, keepdim=True)
                betaa = gamma
                if rnd < self.t_w:
                    betaa = gamma * rnd / self.t_w
                loss = criterion(pred_mix, labels)  # to compute cross entropy loss
                loss += self.js(output1, output2) * betaa
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean()

    def eval_train_Div(self, net, gmm):
        idx_real = []
        idx_real_thre = []
        pseudo_real_thre = []
        criterion = nn.CrossEntropyLoss(reduction='none')
        net.eval()
        with torch.no_grad():
            for idx, images, labels in self.ldr_train:
                idx_real.extend(idx.tolist())
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                p = torch.softmax(logits, dim=1)
                pseudos = torch.argmax(p, dim=1)
                thre_idx = torch.nonzero(torch.max(p, dim=1).values > 0.75, as_tuple=False)[:, 0].tolist()
                idx_real_thre.extend(idx[thre_idx].tolist())
                pseudo_real_thre.extend(pseudos[thre_idx].tolist())
                loss = criterion(logits, labels)
                for b in range(images.size(0)):
                    self.losses[idx[b]] = loss[b]
        losses = deepcopy(self.losses[idx_real])
        losses = (losses - losses.min()) / max(float(losses.max() - losses.min()), 1e-12)
        losses = losses.reshape(-1, 1)

        prob = gmm.predict_proba(losses)
        prob = prob[:, 0]
        torch.cuda.empty_cache()
        return prob, idx_real, idx_real_thre, pseudo_real_thre

    def Generate_resel_dataset(self, net):
        idx_resel_real = []
        net.eval()
        with torch.no_grad():
            for idx, images, labels in self.ldr_relab_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                reg = torch.log(self.pj).repeat(len(idx), 1).to(self.args.device)
                FX = logits - 0.5 * reg
                pseudos = torch.argmax(FX, dim=1).to(self.args.device)
                tags = torch.argmax(labels, dim=1).to(self.args.device)
                idx_resel_real.extend(idx[torch.nonzero(pseudos == tags).squeeze(1)].tolist())
        torch.cuda.empty_cache()
        return idx_resel_real

    def train_Div(self, rnd, net, writer, mean_glob, var_glob, weight_glob, T):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        logging.info(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        criterion = nn.CrossEntropyLoss()
        inv_cov = torch.zeros_like(torch.tensor(var_glob))
        # for i in range(len(var_glob)):
        #     inv_cov[i] = torch.inverse(torch.tensor(var_glob[i]))
        # glob_gmm = GaussianMixture(n_components=2, weights_init=weight_glob, means_init=mean_glob, precisions_init=inv_cov)
        glob_gmm = GaussianMixture(n_components=2)
        glob_gmm.weights_ = weight_glob
        glob_gmm.means_ = mean_glob
        glob_gmm.covariances_ = var_glob
        glob_gmm.precisions_cholesky_ = np.linalg.cholesky(np.linalg.inv(var_glob)).transpose((0, 2, 1))
        prob, idx_real, idx_real_thre, pseudo_real_thre = self.eval_train_Div(net, glob_gmm)
        print(prob)
        print(pseudo_real_thre)
        idx_real = np.array(idx_real)
        idx_real_thre = np.array(idx_real_thre)
        pseudo_real_thre = np.array(pseudo_real_thre)
        relab_idx_real = []
        pseudo_label = []
        # array
        clean_idx_real = idx_real[np.where(prob >= 0.5)[0]]
        noisy_idx_real = idx_real[np.where(prob < 0.5)[0]]
        dir = len(noisy_idx_real) / (len(noisy_idx_real)+len(clean_idx_real))
        logging.info(f'dir{dir}')
        if dir < 0.1:   # clean client
            logging.info('clean')
            self.local_resel_dataset = DatasetSplit(self.args, self.dataset, self.idxs, mode='two')
            self.ldr_resel_train = DataLoader(self.local_resel_dataset, batch_size=self.args.batch_size, shuffle=bool(len(self.local_resel_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
            for epoch in range(T):
                # local train
                net.train()
                for idx, images, images2, labels in self.ldr_resel_train:
                    data, targets = mixup(deepcopy(images), deepcopy(images2), deepcopy(labels), alpha=1)
                    data, targets = data.to(self.args.device), targets.to(self.args.device)
                    _, logits = net(data)
                    loss = criterion(logits, targets)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
        else:   # noisy client
            logging.info('noisy')
            for n, samp in enumerate(idx_real_thre):
                if samp in noisy_idx_real:
                    relab_idx_real.append(samp)
                    pseudo_label.append(pseudo_real_thre[n])
            # construct Drelab
            idx_relab_real = np.concatenate((clean_idx_real, np.array(relab_idx_real, dtype=int)))
            self.relab_dataset = copy(self.dataset)
            self.relab_dataset.targets = deepcopy(self.dataset.targets)
            self.relab_dataset.labels = deepcopy(self.dataset.labels)
            if len(pseudo_label) != 0:
                pseudo_label = torch.tensor(pseudo_label)
                pseudo_target = F.one_hot(pseudo_label, num_classes=self.args.n_classes).numpy()
                self.relab_dataset.targets[relab_idx_real] = pseudo_target
                self.relab_dataset.labels[relab_idx_real] = pseudo_label.numpy()
            self.local_relab_dataset = DatasetSplit(self.args, self.relab_dataset, idx_relab_real)
            self.ldr_relab_train = DataLoader(
                self.local_relab_dataset, batch_size=self.args.batch_size, shuffle=bool(len(self.local_relab_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
            for epoch in range(T):
                # construct Dresel
                idx_resel_real = self.Generate_resel_dataset(net)
                self.local_resel_dataset = DatasetSplit(self.args, self.relab_dataset, idx_resel_real, mode='two')
                self.ldr_resel_train = DataLoader(
                    self.local_resel_dataset, batch_size=self.args.batch_size, shuffle=bool(len(self.local_resel_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
                # local train
                net.train()
                for idx, images, images2, labels in self.ldr_resel_train:
                    data, targets = mixup(deepcopy(images), deepcopy(images2), deepcopy(labels), alpha=1)
                    data, targets = data.to(self.args.device), targets.to(self.args.device)
                    _, logits = net(data)
                    loss = criterion(logits, targets)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
            # self.dataset = self.relab_dataset   # ambiguous(maybe need)
        # whole dataset forward
        net.eval()
        criterion = nn.CrossEntropyLoss(reduction='none')
        with torch.no_grad():
            for j, (idx, images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = criterion(logits, labels)
                if j == 0:
                    p = torch.softmax(logits, dim=1)
                    losses = deepcopy(loss)
                else:
                    p = torch.cat((p, torch.softmax(logits, dim=1)), dim=0)
                    losses = torch.cat((losses, loss), dim=0)
            losses = losses.detach().cpu()
        # update GMM
        if len(losses) >= 2:
            glob_gmm = glob_gmm.fit(losses.unsqueeze(1))
        gmm_idx = np.argsort(glob_gmm.means_.sum(1))  # 0:clean,1:noisy
        # update pj
        p = torch.mean(p, dim=0).cpu()
        m = 0.2
        self.pj = m * self.pj + (1 - m) * p
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), glob_gmm.means_[gmm_idx], glob_gmm.covariances_[gmm_idx], glob_gmm.weights_[gmm_idx]

    def local_warmup(self, net, T):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        net.train()
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        epoch_loss = []
        criterion = nn.CrossEntropyLoss()
        for epoch in range(T):
            print('local_epoch:', epoch)
            batch_loss = []
            for idx, images, labels in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict()

    def eval_train(self, net):
        idx_real = []
        criterion = nn.CrossEntropyLoss(reduction='none')
        net.eval()
        with torch.no_grad():
            for idx, images, labels in self.ldr_train:
                idx_real.extend(idx.tolist())
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = criterion(logits, labels)
                for b in range(images.size(0)):
                    self.losses[idx[b]] = loss[b]
        losses = deepcopy(self.losses[idx_real])
        losses = (losses - losses.min()) / max(float(losses.max() - losses.min()), 1e-12)
        losses = losses.reshape(-1, 1)

        if len(losses) < 2:
            return np.ones(len(losses), dtype=float), idx_real

        # fit a two-component GMM to the loss
        gmm = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=5e-4)
        gmm.fit(losses)
        prob = gmm.predict_proba(losses)
        prob = prob[:, gmm.means_.argmin()]
        torch.cuda.empty_cache()
        return prob, idx_real

    def train_dividemix(self, epoch, net, net2, optimizer, labeled_trainloader, unlabeled_trainloader):
        net.train()
        net2.eval()  # fix one network and train the other
        if not len(labeled_trainloader.dataset) or not len(unlabeled_trainloader.dataset):
            logging.warning('Client %s DivideMix: empty selected subset; no update', self.id)
            return 0.0
        unlabeled_train_iter = iter(unlabeled_trainloader)
        num_iter = (len(labeled_trainloader.dataset) // self.args.batch_size) + 1
        batch_loss = []
        for batch_idx, (inputs_x, inputs_x2, labels_x, w_x) in enumerate(labeled_trainloader):
            try:
                inputs_u, inputs_u2 = next(unlabeled_train_iter)
            except StopIteration:
                unlabeled_train_iter = iter(unlabeled_trainloader)
                inputs_u, inputs_u2 = next(unlabeled_train_iter)
            batch_size = inputs_x.size(0)
            w_x = w_x.view(-1, 1).type(torch.FloatTensor)
            inputs_x, inputs_x2, labels_x, w_x = inputs_x.to(self.args.device), inputs_x2.to(self.args.device), labels_x.to(self.args.device), w_x.to(self.args.device)
            inputs_u, inputs_u2 = inputs_u.to(self.args.device), inputs_u2.to(self.args.device)

            with torch.no_grad():
                # label co-guessing of unlabeled samples
                _, outputs_u11 = net(inputs_u)
                _, outputs_u12 = net(inputs_u2)
                _, outputs_u21 = net2(inputs_u)
                _, outputs_u22 = net2(inputs_u2)

                pu = (torch.softmax(outputs_u11, dim=1) + torch.softmax(outputs_u12, dim=1) + torch.softmax(outputs_u21,
                                                                                                            dim=1) + torch.softmax(
                    outputs_u22, dim=1)) / 4
                T = 0.5
                ptu = pu ** (1 / T)  # temparature sharpening

                targets_u = ptu / ptu.sum(dim=1, keepdim=True)  # normalize
                targets_u = targets_u.detach()

                # label refinement of labeled samples
                _,outputs_x = net(inputs_x)
                _,outputs_x2 = net(inputs_x2)

                px = (torch.softmax(outputs_x, dim=1) + torch.softmax(outputs_x2, dim=1)) / 2
                px = w_x * labels_x + (1 - w_x) * px
                ptx = px ** (1 / T)  # temparature sharpening

                targets_x = ptx / ptx.sum(dim=1, keepdim=True)  # normalize
                targets_x = targets_x.detach()
                # mixmatch
            alpha = 4
            l = np.random.beta(alpha, alpha)
            l = max(l, 1 - l)

            all_inputs = torch.cat([inputs_x, inputs_x2, inputs_u, inputs_u2], dim=0)
            all_targets = torch.cat([targets_x, targets_x, targets_u, targets_u], dim=0)

            idx = torch.randperm(all_inputs.size(0))

            input_a, input_b = all_inputs, all_inputs[idx]
            target_a, target_b = all_targets, all_targets[idx]

            mixed_input = l * input_a + (1 - l) * input_b
            mixed_target = l * target_a + (1 - l) * target_b

            torch.cuda.empty_cache()

            _, logits = net(mixed_input)
            logits_x = logits[:batch_size * 2]
            logits_u = logits[batch_size * 2:]
            warm_up = 20
            criterion = SemiLoss()
            Lx, Lu, lamb = criterion(logits_x, mixed_target[:batch_size * 2], logits_u, mixed_target[batch_size * 2:],
                                     epoch + batch_idx / num_iter, warm_up)

            # regularization
            prior = torch.ones(self.args.n_classes) / self.args.n_classes
            prior = prior.to(self.args.device)
            pred_mean = torch.softmax(logits, dim=1).mean(0)
            penalty = torch.sum(prior * torch.log(prior / pred_mean))

            loss = Lx + lamb * Lu + penalty
            batch_loss.append(loss.item())
            # compute gradient and do SGD step
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            torch.cuda.empty_cache()
        optimizer.zero_grad()
        torch.cuda.empty_cache()
        return np.array(batch_loss).mean()

    def train_DM(self, rnd, net1, net2, writer):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        self.optimizer = torch.optim.Adam(
            net1.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        self.optimizer2 = torch.optim.Adam(
            net2.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # train and update
        epoch_loss = []
        epoch_loss2 = []
        if rnd < 20:    # warm
            net1.train()
            net2.train()
            criterion = nn.CrossEntropyLoss()
            conf_penalty = NegEntropy()
            for epoch in range(self.args.local_ep):
                print('local_epoch1:', epoch)
                batch_loss = []
                for idx, images, labels in self.ldr_train:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    _, logits = net1(images)
                    loss = criterion(logits, labels) + conf_penalty(logits)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    batch_loss.append(loss.item())
                epoch_loss.append(np.array(batch_loss).mean())
            net1.cpu()
            torch.cuda.empty_cache()

            for epoch in range(self.args.local_ep):
                print('local_epoch2:', epoch)
                batch_loss = []
                for idx, images, labels in self.ldr_train:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    _, logits = net2(images)
                    loss = criterion(logits, labels) + conf_penalty(logits)
                    self.optimizer2.zero_grad()
                    loss.backward()
                    self.optimizer2.step()
                    batch_loss.append(loss.item())
                epoch_loss2.append(np.array(batch_loss).mean())
            net2.cpu()
        else:
            for epoch in range(self.args.local_ep):
                prob1, idx_real1 = self.eval_train(net1)
                prob2, idx_real2 = self.eval_train(net2)
                idx_real1 = np.array(idx_real1)
                idx_real2 = np.array(idx_real2)
                # array
                train_net1_labeled_idx = idx_real2[np.where(prob2 > 0.5)[0]]
                train_net1_labeled_prob = prob2[np.where(prob2 > 0.5)[0]]
                train_net1_unlabeled_idx = idx_real2[np.where(prob2 <= 0.5)[0]]
                train_net1_unlabeled_prob = prob2[np.where(prob2 <= 0.5)[0]]
                train_net2_labeled_idx = idx_real1[np.where(prob1 > 0.5)[0]]
                train_net2_labeled_prob = prob1[np.where(prob1 > 0.5)[0]]
                train_net2_unlabeled_idx = idx_real1[np.where(prob1 <= 0.5)[0]]
                train_net2_unlabeled_prob = prob1[np.where(prob1 <= 0.5)[0]]
                # dataset/loader
                train_net1_labeled_dataset = dm_DatasetSplit(self.dataset, train_net1_labeled_idx, train_net1_labeled_prob, mode='labeled')
                train_net1_unlabeled_dataset = dm_DatasetSplit(self.dataset, train_net1_unlabeled_idx, train_net1_unlabeled_prob, mode='unlabeled')
                train_net2_labeled_dataset = dm_DatasetSplit(self.dataset, train_net2_labeled_idx, train_net2_labeled_prob, mode='labeled')
                train_net2_unlabeled_dataset = dm_DatasetSplit(self.dataset, train_net2_unlabeled_idx, train_net2_unlabeled_prob, mode='unlabeled')

                ldr_train_net1_labeled = DataLoader(train_net1_labeled_dataset, batch_size=self.args.batch_size, shuffle=bool(len(train_net1_labeled_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
                ldr_train_net1_unlabeled = DataLoader(train_net1_unlabeled_dataset, batch_size=self.args.batch_size, shuffle=bool(len(train_net1_unlabeled_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
                ldr_train_net2_labeled = DataLoader(train_net2_labeled_dataset, batch_size=self.args.batch_size, shuffle=bool(len(train_net2_labeled_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
                ldr_train_net2_unlabeled = DataLoader(train_net2_unlabeled_dataset, batch_size=self.args.batch_size, shuffle=bool(len(train_net2_unlabeled_dataset)), num_workers=getattr(self.args, 'num_workers', 4))

                epoch_loss.append(self.train_dividemix(rnd, net1, net2, self.optimizer, ldr_train_net1_labeled, ldr_train_net1_unlabeled))  # train net1
                epoch_loss2.append(self.train_dividemix(rnd, net2, net1, self.optimizer2, ldr_train_net2_labeled, ldr_train_net2_unlabeled))  # train net2
            net1.cpu()
            net2.cpu()
        self.optimizer.zero_grad()
        self.optimizer2.zero_grad()
        torch.cuda.empty_cache()
        return net1.state_dict(), np.array(epoch_loss).mean(), net2.state_dict(), np.array(epoch_loss2).mean()

    def train_GCE(self, rnd, net, writer):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # train and update
        epoch_loss = []
        criterion = TruncatedLoss()
        # logit adjustment
        cls_num_list = torch.as_tensor(self.class_num_list, dtype=torch.float32, device=self.args.device)
        cls_p_list = cls_num_list / cls_num_list.sum()
        m_list = torch.log(cls_p_list + 1e-8)
        m_list = m_list.view(1, -1)
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            if rnd < 50 or rnd % 10 != 0:
                net.train()
                for idx, images, labels in self.ldr_train:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    _, logits = net(images)
                    tags = torch.argmax(labels, dim=1).to(self.args.device)
                    loss = criterion(logits+m_list, tags, idx, self.weight)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    batch_loss.append(loss.item())
                    self.iter_num += 1
            else:   # prune
                net.eval()
                for idx, images, labels in self.ldr_train:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    _, logits = net(images)
                    tags = torch.argmax(labels, dim=1).to(self.args.device)
                    self.weight = criterion.update_weight(logits, tags, idx, self.weight)
                net.train()
                for idx, images, labels in self.ldr_train:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    _, logits = net(images)
                    tags = torch.argmax(labels, dim=1).to(self.args.device)
                    loss = criterion(logits, tags, idx, self.weight)
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    batch_loss.append(loss.item())
                    self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        # print(self.weight[self.idxs])
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean()

    def train_SCE(self, rnd, net, writer):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # train and update
        epoch_loss = []
        criterion = SCELoss(alpha=0.1, beta=1.0, num_classes=self.class_num_list)
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            net.train()
            for idx, images, labels in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean()

    def train_ELR(self, rnd, net, writer):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # train and update
        epoch_loss = []
        # logit adjustment
        cls_num_list = torch.as_tensor(self.class_num_list, dtype=torch.float32, device=self.args.device)
        cls_p_list = cls_num_list / cls_num_list.sum()
        m_list = torch.log(cls_p_list + 1e-8)
        m_list = m_list.view(1, -1)
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            net.train()
            for idx, images, labels in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = self.elrloss(idx, logits+m_list, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean()

    def train(self, rnd, noisy_sample_idx, net, writer):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        print(self.class_num_list)
        net.train()
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # adjust_learning_rate(self.optimizer, rnd, self.args.end_epoch, self.lr)
        # train and update
        epoch_loss = []
        # if rnd < 20:
        #     criterion = nn.CrossEntropyLoss()
        # else:
        #     criterion = LogitAdjust(cls_num_list=self.class_num_list)
        criterion = LogitAdjust(cls_num_list=self.class_num_list)
        # criterion = nn.CrossEntropyLoss()
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            for idx, images, labels in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)

                # # CORAL
                # tags = torch.argmax(labels, dim=1).to(self.args.device)
                # ##### Convert class labels for CORAL
                # levels = levels_from_labelbatch(tags,
                #                                 num_classes=self.args.n_classes).to(self.args.device)
                # simple&Coral
                _, logits = net(images)
                # # CORAL
                # # coral_logits = torch.sigmoid(logits)
                # loss = coral_loss(logits, levels)

                # simple
                loss = criterion(logits, labels)

                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        net.cpu()
        self.optimizer.zero_grad()
        # torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean()

    def cache_predictions(self, net):
        """Fedtry2 warm-up: cache predictions with their actual sample IDs."""
        net.eval()
        ids, probabilities = [], []
        with torch.no_grad():
            for idx, images, _ in self.ldr_train:
                _, logits = net(images.to(self.args.device))
                ids.extend(idx.tolist())
                probabilities.append(F.softmax(logits, dim=1).detach().cpu())
        if not probabilities:
            raise ValueError(f"Client {self.id}: cannot cache an empty training set")
        self.prob_idx = ids
        self.prev_prob = torch.cat(probabilities, dim=0)
        net.cpu()

    def _fedgin_war_loss(self, feature, tags, pos_pro, neg_pro, sim_mat, criterion):
        """Original weighted prototype InfoNCE, excluding unavailable keys."""
        total = feature.sum() * 0.0
        if pos_pro is None:
            return total
        positive = pos_pro.detach().to(feature)
        negative = None if neg_pro is None else neg_pro.detach().to(feature)
        valid_positive = torch.isfinite(positive).all(1) & (positive.norm(dim=1) > 1e-12)
        counts = feature.new_tensor(self.temp_class_num_list)
        for cls in tags.unique().tolist():
            if not bool(valid_positive[cls]):
                continue
            rows = torch.where(tags == cls)[0]
            keys = positive[valid_positive & (torch.arange(len(positive), device=feature.device) != cls)]
            # Same-class unreliable prototype; otherwise retain the original
            # similarity-weighted draw from available other-class local prototypes.
            extra = None
            if (getattr(self, 'noisy_proto_flag', [0] * len(positive))[cls]
                    and negative is not None and torch.isfinite(negative[cls]).all()
                    and negative[cls].norm() > 1e-12):
                extra = negative[cls].expand(len(rows), -1)
            elif sim_mat is not None and hasattr(self, 'prototypes'):
                local_keys = self.prototypes.detach().to(feature)
                available = torch.isfinite(local_keys).all(1) & (local_keys.norm(dim=1) > 1e-12)
                available[cls] = False
                choices = torch.where(available)[0]
                if len(choices):
                    scores = sim_mat[cls].detach().to(feature)[choices]
                    scores = torch.nan_to_num(scores)
                    draws = torch.multinomial(F.softmax(scores * 10, dim=0), len(rows), replacement=True)
                    extra = local_keys[choices[draws]]
            if not len(keys) and extra is None:
                continue
            paired_keys = keys.unsqueeze(0).expand(len(rows), -1, -1)
            if extra is not None:
                paired_keys = torch.cat((paired_keys, extra.unsqueeze(1)), dim=1)
            losses = criterion(feature[rows], positive[cls].expand(len(rows), -1), paired_keys)
            total = total + (1.0 - counts[cls] / counts.sum().clamp_min(1.0)) * losses.sum()
        return total / max(len(tags), 1)

    def train2(self, rnd, noisy_sample_idx, y_train_real, tea_net, stu_net, writer, sim_mat=None, pos_pro=None, neg_pro=None):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        warm_rounds = int(getattr(self.args, 'fedgin_warm_rounds', 10))
        if rnd >= warm_rounds and not len(self.temp_idxs):
            logging.warning('Fedtry2 client %s: RSS selected no samples; skip this local update.', self.id)
            self.diagnostic_probabilities = None
            self.diagnostic_ce_loss = float('nan')
            stu_net.cpu()
            tea_net.cpu()
            return stu_net.state_dict(), 0.0, torch.tensor(0.0), 0
        total_entropy = 0
        total_samples = 0
        stu_net.eval()
        with torch.no_grad():
            for j, (idx, images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                feature, logit = stu_net(images)
                probabilities = F.softmax(logit, dim=1)
                entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-10), dim=1)
                total_entropy += torch.sum(entropy)
                total_samples += images.size(0)
        average_entropy_before = total_entropy / total_samples

        stu_net.train()
        self.optimizer = torch.optim.Adam(
            stu_net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # adjust_learning_rate(self.optimizer, rnd, self.args.end_epoch, self.lr)
        # train and update
        epoch_loss = []

        if rnd >= warm_rounds:
            tea_net.eval()
            criterion = LogitAdjust(cls_num_list=self.temp_class_num_list)
            # criterion = nn.CrossEntropyLoss()
            kl_div = nn.KLDivLoss(reduction='batchmean')
            s_loss = SupConLoss()
            pro_loss = InfoNCE(temperature=0.1, negative_mode='paired', reduction='none')  # Explicit original library default.
            # pro_loss = InfoNCE(negative_mode='paired')
            for epoch in range(self.args.local_ep):
                print('local_epoch:', epoch)
                batch_loss = []
                all = 0
                for idx, images, labels in self.ldr_temp_train:
                    if len(idx) > 0:
                        images, labels = images.to(self.args.device), labels.to(self.args.device)
                        feature2, logits = stu_net(images)
                        loss = criterion(logits, labels)
                        tags = torch.argmax(labels, dim=1)
                        if getattr(self.args, 'fedgin_scl', 1) and len(tags) > 1:
                            scl_loss = s_loss(F.normalize(feature2, dim=1).unsqueeze(1), tags)
                            loss = loss + float(getattr(self.args, 'fedgin_scl_weight', 1.0)) * scl_loss
                        if getattr(self.args, 'fedgin_kd', 1):
                            with torch.no_grad():
                                _, logits_tea = tea_net(images)
                            kl_loss = kl_div(F.log_softmax(logits, dim=1), F.softmax(logits_tea, dim=1))
                            loss = loss + float(getattr(self.args, 'fedgin_kd_weight', 1.0)) * kl_loss
                        if getattr(self.args, 'fedgin_war', 1):
                            war_loss = self._fedgin_war_loss(feature2, tags, pos_pro, neg_pro, sim_mat, pro_loss)
                            loss = loss + float(getattr(self.args, 'fedgin_war_weight', 1.0)) * war_loss
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
                        batch_loss.append(loss.item())
                        self.iter_num += 1
                self.epoch = self.epoch + 1
                epoch_loss.append(np.array(batch_loss).mean())
                print(np.array(batch_loss).mean())
                #     if len(idx) > 1:
                #         all += len(idx)
                #         images, labels = images.to(self.args.device), labels.to(self.args.device)
                #         feature2, logits = stu_net(images)
                #
                #         # InfoNCE loss
                #         query = feature2
                #         tags = torch.argmax(labels, dim=1)
                #         positive_key = pos_pro[tags]
                #         negative_key = torch.zeros(len(idx), self.args.n_classes, feature.size(1))
                #         for i in range(len(idx)):
                #             temp = deepcopy(pos_pro)
                #             if self.noisy_proto_flag[tags[i]] == 0:
                #                 sim_lab = deepcopy(sim_mat[tags[i]])
                #                 sim_lab[tags[i]] = float("-inf")
                #                 sim_lab = F.softmax(sim_lab * 10)
                #                 categorical = dist.Categorical(sim_lab)
                #                 new_tag = categorical.sample().item()
                #                 temp[tags[i]] = self.prototypes[new_tag]
                #             else:
                #                 temp[tags[i]] = neg_pro[tags[i]]
                #             negative_key[i] = deepcopy(temp)
                #         positive_key = positive_key.to(self.args.device)
                #         negative_key = negative_key.to(self.args.device)
                #         p_loss = pro_loss(query, positive_key, negative_key)
                #         # weighted ploss
                #         n_class = torch.tensor(self.temp_class_num_list).to(self.args.device)
                #         weight = n_class[tags]
                #         lossp = (1 - weight / torch.sum(n_class)) * p_loss
                #         weight_ploss = torch.sum(lossp) / len(p_loss)
                #
                #         # _, logits_tea = tea_net(images)
                #         # student_softmax = F.log_softmax(logits, dim=1)
                #         # teacher_softmax = F.softmax(logits_tea, dim=1)
                #         # kl_loss = kl_div(student_softmax, teacher_softmax)
                #         feature2 = F.normalize(feature2, dim=1)
                #         scl_loss = s_loss(feature2.unsqueeze(1), torch.argmax(labels, dim=1))
                #         # loss = criterion(logits, soft_labels)
                #         # loss = criterion(logits, labels) + weight_ploss + scl_loss
                #         loss = criterion(logits, labels)
                #         self.optimizer.zero_grad()
                #         loss.backward()
                #         self.optimizer.step()
                #         batch_loss.append(loss.item())
                #         self.iter_num += 1
                # logging.info(f'num:{all}')
                # self.epoch = self.epoch + 1
                # epoch_loss.append(np.array(batch_loss).mean())
                # print(np.array(batch_loss).mean())

        else:
            self.temp_idxs = []
            # criterion_nl = torch.nn.NLLLoss(weight=(torch.tensor(self.class_num_list).float()/sum(self.class_num_list)).to(self.args.device))
            criterion = LogitAdjust(cls_num_list=self.class_num_list)
            for epoch in range(self.args.local_ep):
                print('local_epoch:', epoch)
                batch_loss = []
                for idx, images, labels in self.ldr_train:
                    if len(idx) > 0:
                        images, labels = images.to(self.args.device), labels.to(self.args.device)
                        # if sim_mat is None:
                        #     labels_nl = randomize_labels(labels)
                        # else:
                        #     labels_nl = sim_labels(labels, sim_mat)
                        feature2, logits = stu_net(images)
                        # print(feature2.shape, logits.shape)
                        # s_neg = torch.log(torch.clamp(1. - F.softmax(logits, -1), min=1e-5, max=1.))
                        # loss_nl = criterion_nl(s_neg, torch.argmax(labels_nl, dim=1))
                        # loss = criterion(logits, labels) + loss_nl
                        loss = criterion(logits, labels)
                        # loss = loss_nl
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
                        batch_loss.append(loss.item())
                        self.iter_num += 1
                self.epoch = self.epoch + 1
                epoch_loss.append(np.array(batch_loss).mean())
                print(np.array(batch_loss).mean())

        total_entropy = 0
        total_samples = 0
        diagnostic_probabilities = []
        diagnostic_ce_sum = 0.0
        stu_net.eval()
        with torch.no_grad():  # 禁用梯度计算
            for j, (idx, images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                feature, logit = stu_net(images)
                probabilities = F.softmax(logit, dim=1)  # 计算预测概率
                diagnostic_probabilities.append(probabilities.detach().cpu())
                diagnostic_ce_sum += F.cross_entropy(logit, labels, reduction='sum').item()
                entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-10), dim=1)
                total_entropy += torch.sum(entropy)
                total_samples += images.size(0)
        average_entropy_after = total_entropy / total_samples
        # Consumed and released by the caller for the console-only LID diagnostic.
        self.diagnostic_probabilities = torch.cat(diagnostic_probabilities, dim=0)
        self.diagnostic_ce_loss = diagnostic_ce_sum / total_samples

        stu_net.cpu()
        tea_net.cpu()
        self.optimizer.zero_grad()
        # torch.cuda.empty_cache()
        return stu_net.state_dict(), np.array(epoch_loss).mean(), average_entropy_after - average_entropy_before, len(self.temp_idxs)

    def train_noise(self, net, writer, generate_epoch, args, real_noise_rate, dataset_train):
        net.train()
        # set the optimizer
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # train and update
        epoch_loss = []
        ce_criterion = nn.CrossEntropyLoss()
        for epoch in range(generate_epoch):
            batch_loss = []
            for (train_dataset_idx, images, labels) in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = ce_criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
        # add noise
        net.eval()
        logging.info(
            f"client{self.id}, train: {np.sum(dataset_train[self.idxs], axis=0)}, total: {len(self.idxs)}")
        for (train_dataset_idx, images, labels) in self.ldr_train:
            batch_list = list(range(len(images)))
            noise_idx = random.sample(batch_list, ceil(real_noise_rate * len(images)))
            images, labels = images[noise_idx].to(self.args.device), labels[noise_idx].to(self.args.device)
            train_dataset_idx = train_dataset_idx[noise_idx]
            _, logits = net(images)
            max_indices = torch.argsort(logits, dim=1)[:, -2:]
            max_indices = max_indices.flip(1)
            for i in range(len(max_indices)):
                if max_indices[i, 0].item() == torch.argmax(labels[i]):
                    dataset_train[train_dataset_idx[i]] = F.one_hot(max_indices[i, 1], num_classes=args.n_classes).cpu().numpy()
                else:
                    dataset_train[train_dataset_idx[i]] = F.one_hot(max_indices[i, 0], num_classes=args.n_classes).cpu().numpy()
        logging.info(
            f"client{self.id}, train: {np.sum(dataset_train[self.idxs], axis=0)}, total: {len(self.idxs)}")
        return dataset_train

    def train_IDN_noise(self, net, writer, generate_epoch, args, real_noise_rate, dataset_train, temperature, global_model=False, name=None):
        start_epoch = 5
        if name:
            self.local_dataset = DatasetSplit(self.args, self.dataset, self.idxs, name)
            self.ldr_train = DataLoader(
                self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
        if real_noise_rate != 0:
            if not global_model:
                net.train()
                logits_mom = torch.zeros((len(dataset_train), args.n_classes))
                self.optimizer = torch.optim.Adam(
                    net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
                ce_criterion = nn.CrossEntropyLoss()
                # ce_criterion = LogitAdjust(cls_num_list=self.class_num_list)
                for epoch in range(generate_epoch):
                    net.train()
                    batch_loss = []
                    for (train_dataset_idx, images, labels) in self.ldr_train:
                        images, labels = images.to(self.args.device), labels.to(self.args.device)
                        _, logits = net(images)
                        loss = ce_criterion(logits, labels)
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
                        batch_loss.append(loss.item())
                        self.iter_num += 1
                    self.epoch = self.epoch + 1
                    if epoch >= start_epoch:
                        net.eval()
                        for (train_dataset_idx, images, labels) in self.ldr_train:
                            images, labels = images.to(self.args.device), labels.to(self.args.device)
                            _, logits = net(images)
                            logits = F.softmax(logits / temperature, dim=1)
                            logits_mom[train_dataset_idx] += logits.detach().cpu()

                    if epoch == generate_epoch - 1:  # add_noise
                        noise_num = int(real_noise_rate * len(self.idxs))
                        logits_mom = logits_mom / (generate_epoch-start_epoch)
                        # logits_mom = F.softmax(logits_mom / temperature, dim=1)
                        fake_label = row_random_noise_sample(logits_mom[self.idxs], np.argmax(dataset_train, axis=1)[self.idxs], self.args)

                        # max logit except real
                        result = row_max_except_element(logits_mom[self.idxs], np.argmax(dataset_train, axis=1)[self.idxs])
                        sorted_indices = torch.argsort(result.values, descending=True)
                        noise_label = torch.from_numpy(fake_label[sorted_indices])
                        real_label = torch.from_numpy((np.argmax(dataset_train, axis=1)[self.idxs])[sorted_indices])
                        ordinal_level = (torch.sum(torch.abs(noise_label[:noise_num] - real_label[:noise_num]))/noise_num).item()
                        # noise_label = result.indices[sorted_indices]
                        real_index = torch.tensor(self.idxs)[sorted_indices]
                        dataset_train[real_index[:noise_num]] = F.one_hot(noise_label[:noise_num], num_classes=args.n_classes).cpu().numpy()

                        # dataset_train[torch.tensor(self.idxs)[:noise_num]] = F.one_hot(torch.tensor(fake_label)[:noise_num],
                        #                                                   num_classes=args.n_classes).cpu().numpy()
                net = net.to('cpu')
                torch.cuda.empty_cache()
                return dataset_train, real_index[:noise_num], ordinal_level

            else:
                net.load_state_dict(torch.load(
                    "./legacy_checkpoints/f17k_0.5_1_Resnet18_knowledge_new_bestbacc/FedAVG_32_0.0001_1/models/model_best_run0.pth"))
                net.eval()
                logits_mom = torch.zeros((len(dataset_train), args.n_classes))
                for (train_dataset_idx, images, labels) in self.ldr_train:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    _, logits = net(images)
                    logits = F.softmax(logits / temperature, dim=1)
                    logits_mom[train_dataset_idx] += logits.detach().cpu()
                noise_num = int(real_noise_rate * len(self.idxs))
                fake_label = row_random_noise_sample(logits_mom[self.idxs], np.argmax(dataset_train, axis=1)[self.idxs],
                                                     self.args)

                # max logit except real
                result = row_max_except_element(logits_mom[self.idxs], np.argmax(dataset_train, axis=1)[self.idxs])
                sorted_indices = torch.argsort(result.values, descending=True)
                noise_label = torch.from_numpy(fake_label[sorted_indices])
                real_label = torch.from_numpy((np.argmax(dataset_train, axis=1)[self.idxs])[sorted_indices])
                ordinal_level = (
                            torch.sum(torch.abs(noise_label[:noise_num] - real_label[:noise_num])) / noise_num).item()
                real_index = torch.tensor(self.idxs)[sorted_indices]
                dataset_train[real_index[:noise_num]] = F.one_hot(noise_label[:noise_num],
                                                                  num_classes=args.n_classes).cpu().numpy()
                net = net.to('cpu')
                torch.cuda.empty_cache()
                return dataset_train, real_index[:noise_num], ordinal_level
        else:
            return dataset_train, [-1], 0

    def new_ordinal_noise(self, real_noise_rate, dataset_train, std, name=None):
        if real_noise_rate != 0:
            # if name:
            #     self.local_dataset = DatasetSplit(self.args, self.dataset, self.idxs, name)
            #     self.ldr_train = DataLoader(
            #         self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
            noise_num = int(real_noise_rate * len(self.idxs))
            noise_samples_client_idx = torch.tensor(random.sample(range(len(self.idxs)), noise_num))
            noise_samples_real_idx = torch.tensor(self.idxs)[noise_samples_client_idx]
            real_labels = torch.from_numpy(np.argmax(dataset_train, axis=1)[noise_samples_real_idx])
            noise_labels = []
            for i in range(noise_num):  # random noise gen
                noise_label = self.discrete_gaussian_sample_no_mean(real_labels[i], std)
                noise_labels.append(noise_label)
            ordinal_level = (
                    torch.sum(torch.abs(torch.tensor(noise_labels) - real_labels)) / noise_num).item()
            real_index = noise_samples_real_idx
            dataset_train[noise_samples_real_idx] = F.one_hot(torch.tensor(noise_labels),
                                                              num_classes=self.args.n_classes).cpu().numpy()
            return dataset_train, real_index, ordinal_level
        else:
            return dataset_train, torch.tensor([]), 0

    def aaai_IDN_noise(self, net, writer, generate_epoch, args, real_noise_rate, dataset_train, temperature, global_model=False, name=None):
        start_epoch = 0
        if name:
            self.local_dataset = DatasetSplit(self.args, self.dataset, self.idxs, name)
            self.ldr_train = DataLoader(
                self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
        if real_noise_rate != 0:
            if not global_model:
                net.train()
                logits_mom = torch.zeros((len(dataset_train), args.n_classes))
                self.optimizer = torch.optim.Adam(
                    net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
                ce_criterion = nn.CrossEntropyLoss()
                # ce_criterion = LogitAdjust(cls_num_list=self.class_num_list)
                for epoch in range(generate_epoch):
                    net.train()
                    batch_loss = []
                    for (train_dataset_idx, images, labels) in self.ldr_train:
                        images, labels = images.to(self.args.device), labels.to(self.args.device)
                        _, logits = net(images)
                        loss = ce_criterion(logits, labels)
                        self.optimizer.zero_grad()
                        loss.backward()
                        self.optimizer.step()
                        batch_loss.append(loss.item())
                        self.iter_num += 1
                    self.epoch = self.epoch + 1
                    if epoch >= start_epoch:
                        net.eval()
                        for (train_dataset_idx, images, labels) in self.ldr_train:
                            images, labels = images.to(self.args.device), labels.to(self.args.device)
                            _, logits = net(images)
                            logits = F.softmax(logits / temperature, dim=1)
                            logits_mom[train_dataset_idx] += logits.detach().cpu()

                    if epoch == generate_epoch - 1:  # add_noise
                        # noise_num = int(real_noise_rate * len(self.idxs))
                        noise_num = 2465
                        logits_mom = logits_mom / (generate_epoch-start_epoch)
                        # logits_mom = F.softmax(logits_mom / temperature, dim=1)
                        fake_label = row_aaai_noise_sample(logits_mom[self.idxs], np.argmax(dataset_train, axis=1)[self.idxs], self.args)

                        # max logit except real
                        result = row_max_except_element(logits_mom[self.idxs], np.argmax(dataset_train, axis=1)[self.idxs])
                        sorted_indices = torch.argsort(result.values, descending=True)
                        noise_label = torch.from_numpy(fake_label[sorted_indices])
                        real_label = torch.from_numpy((np.argmax(dataset_train, axis=1)[self.idxs])[sorted_indices])
                        ordinal_level = (torch.sum(torch.abs(noise_label[:noise_num] - real_label[:noise_num]))/noise_num).item()
                        # noise_label = result.indices[sorted_indices]
                        real_index = torch.tensor(self.idxs)[sorted_indices]
                        dataset_train[real_index[:noise_num]] = F.one_hot(noise_label[:noise_num], num_classes=args.n_classes).cpu().numpy()

                        # dataset_train[torch.tensor(self.idxs)[:noise_num]] = F.one_hot(torch.tensor(fake_label)[:noise_num],
                        #                                                   num_classes=args.n_classes).cpu().numpy()
                net = net.to('cpu')
                torch.cuda.empty_cache()
                return dataset_train, real_index[:noise_num], ordinal_level
        else:
            return dataset_train, torch.tensor([]), 0


    def discrete_gaussian_sample_no_mean(self, L, a):
        sigma = a * np.sqrt(np.pi / 2)
        flag = 0
        while flag == 0:
            continuous_samples = np.random.normal(loc=L, scale=sigma)
            discrete_samples = np.round(continuous_samples).astype(int)
            if 0 <= discrete_samples <= self.args.n_classes - 1 and discrete_samples != L:
                flag = 1
        return discrete_samples

    # other methods
    def train_FedCorr(self, net, w_g, mu=1):  # This function is the local training process of FedCorr
        net.train()
        net_glob = w_g
        # set the optimizer
        optimizer = torch.optim.Adam(net.parameters(), lr=self.lr, betas=(0.9, 0.99), amsgrad=False)
        print(f"id: {self.id}, num: {len(self.local_dataset)}, lr: {self.lr}")
        loss_func = LogitAdjust(cls_num_list=self.class_num_list)
        #loss_func = nn.CrossEntropyLoss()
        epoch_loss = []
        for _ in range(self.args.local_ep):
            batch_loss = []
            # use/load data from split training set "ldr_train"
            for i, (_, images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                inputs, targets_a, targets_b, lam = mixup_data(images, labels, 1)
                net.zero_grad()
                _, log_probs = net(inputs)
                loss = mixup_criterion(loss_func, log_probs, targets_a, targets_b, lam)
                if i > 0:
                    w_diff = torch.tensor(0.).to(self.args.device)
                    for w, w_t in zip(net_glob.parameters(), net.parameters()):
                        w_diff += torch.pow(torch.norm(w - w_t), 2)
                    w_diff = torch.sqrt(w_diff)
                    loss += 5. * mu * w_diff
                loss.backward()
                optimizer.step()
                batch_loss.append(loss.item())
            epoch_loss.append(sum(batch_loss) / len(batch_loss))
        return net.state_dict(), sum(epoch_loss) / len(epoch_loss)

    def get_output(self, net):
        net.eval()
        #loss_func = LogitAdjust(cls_num_list=self.class_num_list)
        loss_func = nn.CrossEntropyLoss(reduction='none')
        with torch.no_grad():
            for i, (_, images, labels) in enumerate(self.ldr_train_unshuffle):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, outputs = net(images)
                # print(outputs)
                # print(labels)
                #loss = loss_func(outputs, labels, redu='none')
                loss = loss_func(outputs, labels)

                if i == 0:
                    output_whole = np.array(torch.softmax(outputs, dim=1).cpu())
                    loss_whole = np.array(loss.cpu())
                    # label_whole = np.array(labels.cpu())
                else:
                    output_whole = np.concatenate(
                        (output_whole, torch.softmax(outputs, dim=1).cpu()), axis=0)
                    loss_whole = np.concatenate((loss_whole, loss.cpu()), axis=0)
                    # label_whole = np.concatenate((label_whole, labels.cpu()), axis=0)
        return output_whole, loss_whole


    def train_LA(self, net, writer):
        net.train()
        # set the optimizer
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)

        # train and update
        epoch_loss = []
        ce_criterion = LogitAdjust(cls_num_list=self.class_num_list)
        # ce_criterion = nn.CrossEntropyLoss()
        for epoch in range(self.args.local_ep):
            batch_loss = []
            for (_, images, labels) in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = net(images)
                loss = ce_criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
        net = net.to('cpu')
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean()

    def train_FedNoRo(self, student_net, teacher_net, writer, weight_kd):
        student_net.train()
        teacher_net.eval()
        # set the optimizer
        self.optimizer = torch.optim.Adam(
            student_net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)

        # train and update
        epoch_loss = []
        criterion = LA_KD(cls_num_list=self.class_num_list)

        for epoch in range(self.args.local_ep):
            batch_loss = []
            for (img_idx, images, labels) in self.ldr_train:
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                _, logits = student_net(images)
                with torch.no_grad():
                    _, teacher_output = teacher_net(images)
                    soft_label = torch.softmax(teacher_output / 0.8, dim=1)
                loss = criterion(logits, labels, soft_label, weight_kd)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
        student_net = student_net.to('cpu')
        teacher_net = teacher_net.to('cpu')
        torch.cuda.empty_cache()
        return student_net.state_dict(), np.array(epoch_loss).mean()

    def train_try(self, rnd, net, writer, noisy_idx, netori):
        assert len(self.ldr_train.dataset) == len(self.idxs)
        print(f"Client ID: {self.id}, Num: {len(self.ldr_train.dataset)}")
        net.train()
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # adjust_learning_rate(self.optimizer, rnd, self.args.end_epoch, self.lr)
        # train and update
        epoch_loss = []
        # criterion = nn.CrossEntropyLoss()
        criterion = LogitAdjust(cls_num_list=self.class_num_list)
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            for j, (idx, images, labels) in enumerate(self.ldr_train):
                images, labels = images.to(self.args.device), labels.to(self.args.device)
                feature, logits = net(images)
                loss = criterion(logits, labels)
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                batch_loss.append(loss.item())
                self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        d = model_dist(net.state_dict(), netori.state_dict())
        net.cpu()
        self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean(), d

    def global_eval(self, rnd, net, noisy_idx, writer, client_type, y_train_real, sim_glob, cum=True):
        self.noisy_proto_flag = [1] * self.args.n_classes
        self.temp_idxs = []
        temp_idxs = []
        if self.corr == 0:  # first time select
            if cum:
                net.eval()
                criterion = nn.CrossEntropyLoss(reduction='none')
                with torch.no_grad():   # forward
                    noisy = []
                    idx_real = []
                    for j, (idx, images, labels) in enumerate(self.ldr_train):
                        idx_real.extend(idx.tolist())
                        # noisy.extend([int(i + j * self.args.batch_size) for i, elem in enumerate(idx) if elem in noisy_idx])
                        images, labels = images.to(self.args.device), labels.to(self.args.device)
                        feature, logit = net(images)
                        loss = criterion(logit, labels)
                        if j == 0:
                            features = deepcopy(feature)
                            labs = deepcopy(labels)
                            logits = deepcopy(logit)
                            losses = deepcopy(loss)
                        else:
                            features = torch.cat((features, feature), dim=0)
                            labs = torch.cat((labs, labels), dim=0)
                            logits = torch.cat((logits, logit), dim=0)
                            losses = torch.cat((losses, loss), dim=0)
                    features = features.detach().cpu()
                    logits = logits.detach().cpu()
                    labs = labs.detach().cpu()
                    losses = losses.detach().cpu()
                    losses = losses.unsqueeze(1).numpy()
                    tags = torch.argmax(labs, dim=1)
                    probs = F.softmax(logits, dim=1)
                    probs = probs.float()
                    is_fedgin = getattr(self.args, 'exp', '') == 'Fedtry2'
                    if is_fedgin:
                        if not hasattr(self, 'prev_prob'):
                            raise RuntimeError(f'Client {self.id}: warm-up predictions must be cached before RSS')
                        old_positions = {sample_id: position for position, sample_id in enumerate(self.prob_idx)}
                        if len(old_positions) != len(self.prob_idx) or set(old_positions) != set(idx_real):
                            raise RuntimeError(f'Client {self.id}: RSS history and current sample IDs differ')
                        old_order = [old_positions[sample_id] for sample_id in idx_real]
                        probs_change = probs - self.prev_prob[old_order]
                        observed_labels = torch.tensor(self.dataset.labels[idx_real])
                        # Optional RSS score only: history alignment and GMM selection remain unchanged.
                        if getattr(self.args, 'fedgin_rss_score', 'growth') == 'margin':
                            beta = float(getattr(self.args, 'fedgin_rss_beta', 0.25))
                            smooth_probs = (1.0 - beta) * probs + beta * self.prev_prob[old_order]
                            label_column = observed_labels.long().view(-1, 1)
                            other_probs = smooth_probs.clone()
                            other_probs.scatter_(1, label_column, float('-inf'))
                            prob_change_label = (smooth_probs.gather(1, label_column)
                                                 - other_probs.max(dim=1, keepdim=True).values)
                        else:
                            prob_change_label = compute_tensor_c(probs_change, observed_labels, sim_glob)
                        # Advance the history only after a successful same-subject comparison.
                        self.prob_idx = list(idx_real)
                        self.prev_prob = probs.detach().clone()
                    elif rnd == 0:
                        self.prob_idx = idx_real
                        self.prev_prob = probs
                    elif rnd == 4:
                        index_map = {value: idx for idx, value in enumerate(idx_real)}
                        new_order = [index_map[value] for value in self.prob_idx]
                        probs_reordered = self.prev_prob[new_order]
                        self.prob_idx = idx_real
                        self.prev_prob = probs
                        probs_change = probs - probs_reordered
                        real_labels = torch.tensor(self.dataset.labels[idx_real])
                        prob_change_label = compute_tensor_c(probs_change, real_labels, sim_glob)
                    # elif rnd % 5 == 4:
                    #     index_map = {value: idx for idx, value in enumerate(idx_real)}
                    #     new_order = [index_map[value] for value in self.prob_idx]
                    #     probs_reordered = self.prev_prob[new_order]
                    #     self.prob_idx = idx_real
                    #     self.prev_prob = probs
                    #     probs_change = probs - probs_reordered
                    #     real_labels = torch.tensor(self.dataset.labels[idx_real])
                    #     prob_change_label = compute_tensor_c(probs_change, real_labels, sim_glob)
                    else:
                        index_map = {value: idx for idx, value in enumerate(idx_real)}
                        new_order = [index_map[value] for value in self.prob_idx]
                        probs_reordered = self.prev_prob[new_order]
                        probs_change = probs - probs_reordered
                        real_labels = torch.tensor(self.dataset.labels[idx_real])
                        prob_change_label = compute_tensor_c(probs_change, real_labels, sim_glob)
                    if rnd != 0:
                        print(sim_glob)
                    # clean = list(set(range(len(probs))) - set(noisy))
                    # for i in range(self.args.n_classes):
                    #     idx_class = torch.nonzero(tags == i).squeeze().tolist()
                    #     idx_noisy_class = list(set(idx_class).intersection(set(noisy)))
                    #     idx_clean_class = list(set(idx_class).intersection(set(clean)))
                    #     logging.info(
                    #         f'client{self.id}class{i}clean mean probs:{torch.mean(probs[idx_clean_class], dim=0)}')
                    #     logging.info(
                    #         f'client{self.id}class{i}noisy mean probs:{torch.mean(probs[idx_noisy_class], dim=0)}')

                    # feature analysis
                    prototypes = torch.zeros(self.args.n_classes, features.size(1))
                    prototypes_noisy = torch.zeros(self.args.n_classes, features.size(1))
                    avg_dis = torch.zeros(self.args.n_classes)
                # sample selection
                    # find clean
                    max_values, argmax_indices = torch.max(probs, dim=1)
                    outlier_indices = []
                    visual_indices = []
                    outlier_indices2 = []
                    sq = 0
                    con = 0
                    w_loss = SamplesLoss(loss="sinkhorn", p=2, blur=.05)
                    for i in range(self.args.n_classes):  # 按max idx mae gmm
                        loss = []
                        class_idx1 = torch.nonzero(tags == i).flatten()
                        class_idx5 = torch.where(argmax_indices == i)[0]
                        class_idx = torch.unique(torch.cat((class_idx1, class_idx5)))[
                            torch.isin(torch.unique(torch.cat((class_idx1, class_idx5))), class_idx1) & torch.isin(
                                torch.unique(torch.cat((class_idx1, class_idx5))),
                                class_idx5)]    # part of tags
                        # class_idx = class_idx1

                        class_idx2 = torch.where(argmax_indices == i)[0]   # intra-class confidence sample selection
                        class_idx3 = torch.nonzero(tags != i).flatten()
                        class_idx4 = torch.unique(torch.cat((class_idx3, class_idx2)))[
                            torch.isin(torch.unique(torch.cat((class_idx3, class_idx2))), class_idx3) & torch.isin(
                                torch.unique(torch.cat((class_idx3, class_idx2))),
                                class_idx2)]    # label not best but class i best(need to adjust label)--对困难类别显著提升P和R，简单类P前期差后期差不多/对最困难的客户端和loss二分类差别不大

                        if len(class_idx1) > 1:
                            if is_fedgin or rnd != 0:
                                gmm = GaussianMixture(n_components=2, random_state=i).fit(prob_change_label[class_idx1])
                                gmm_pred = gmm.predict(prob_change_label[class_idx1])
                                clean_class_idx = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                                noise_class_idx = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                                clean_class_idx = class_idx1[clean_class_idx].tolist()
                                noise_class_idx = class_idx1[noise_class_idx].tolist()
                            else:
                                # inter-class sharpness sample selection
                                for s in class_idx1:
                                    pseudo_labels = torch.tensor([i])
                                    pseudo_targets = F.one_hot(pseudo_labels, num_classes=self.args.n_classes)
                                    loss.append(w_loss(probs[s].unsqueeze(0), pseudo_targets.float()).item())
                                loss = torch.tensor(loss).unsqueeze(1).numpy()
                                gmm = GaussianMixture(n_components=2, random_state=i).fit(loss)
                                gmm_pred = gmm.predict(loss)
                                clean_class_idx = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                                noise_class_idx = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                                clean_class_idx = class_idx1[clean_class_idx].tolist()
                                noise_class_idx = class_idx1[noise_class_idx].tolist()
                        else:
                            clean_class_idx = []
                            noise_class_idx = class_idx1.tolist()

                        # loss = []
                        # if len(class_idx4) > 1:
                        #     # inter-class sharpness sample selection
                        #     for s in class_idx4:
                        #         pseudo_labels = torch.tensor([i])
                        #         pseudo_targets = F.one_hot(pseudo_labels, num_classes=self.args.n_classes)
                        #         loss.append(w_loss(probs[s].unsqueeze(0), pseudo_targets.float()).item())
                        #     loss = torch.tensor(loss).unsqueeze(1).numpy()
                        #     gmm = GaussianMixture(n_components=2, random_state=i).fit(loss)
                        #     gmm_pred = gmm.predict(loss)
                        #     clean_class_idx4 = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                        #     noise_class_idx4 = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                        #     clean_class_idx4 = class_idx4[clean_class_idx4].tolist()
                        #     noise_class_idx4 = class_idx4[noise_class_idx4].tolist()

                        # clean_class_idx += class_idx4.tolist()    # w/i not label
                        # clean_class_idx += clean_class_idx4    # w/i not label

                        Ni = list(set(class_idx1.tolist()) - set(clean_class_idx))
                        self.Ni_real[i] = torch.tensor(idx_real)[Ni].tolist()
                        self.Ni_probs[i] = probs[Ni]

                        if len(noise_class_idx) == 0 or len(class_idx1) == 0:
                            self.noisy_proto_flag[i] = 0
                        outlier_indices.extend(clean_class_idx)
                        visual_indices.append(clean_class_idx)
                        outlier_indices2.extend(noise_class_idx)
                        if len(clean_class_idx) != 0:
                            mean_features = torch.mean(features[clean_class_idx], dim=0)
                            prototypes[i] = mean_features
                        if len(noise_class_idx) != 0:
                            mean_noisy_features = torch.mean(features[noise_class_idx], dim=0)
                            prototypes_noisy[i] = mean_noisy_features
                        # if len(clean_class_idx) != 0:
                        #     noises_class_idx = list(set(class_idx1.tolist()) - set(clean_class_idx))
                        #     cosine_similarities = F.cosine_similarity(features[noises_class_idx], mean_features.unsqueeze(0), dim=1)
                        #     variance = torch.var(cosine_similarities)
                        #     sq += variance.item()
                        #     con += 1

                        real_class_idx = torch.nonzero(torch.tensor(y_train_real[idx_real]) == i).squeeze().tolist()
                        if isinstance(real_class_idx, int):
                            real_class_idx = [real_class_idx]
                        # select_PR
                        count_idx = set(real_class_idx).intersection(set(clean_class_idx))
                        writer.add_scalar(f'client{self.id}/dual_select_P_of_class{i}',
                                          len(count_idx) / (len(clean_class_idx) + 0.00000001), rnd)
                        writer.add_scalar(f'client{self.id}/dual_select_R_of_class{i}',
                                          len(count_idx) / (len(real_class_idx) + 0.00000001), rnd)
                        # actual_w/o sel_PR
                        count_idx = set(real_class_idx).intersection(set(class_idx1.tolist()))
                        writer.add_scalar(f'client{self.id}/actual_P_of_class{i}',
                                          len(count_idx) / (len(class_idx1) + 0.00000001), rnd)
                        writer.add_scalar(f'client{self.id}/actual_R_of_class{i}',
                                          len(count_idx) / (len(real_class_idx) + 0.00000001), rnd)

                        if client_type == 1 or client_type == 0:    # easy noise client
                            # new DSS re-label
                            adj_idx = torch.tensor(idx_real)[clean_class_idx].tolist()
                            temp_idxs.append(adj_idx)   # corr label i idx real
                            self.temp_idxs += adj_idx   # train idx real

                        sim_loc = cosine_similarity_matrix(prototypes)
                        sorted_tensor, _ = torch.sort(sim_loc, dim=1, descending=True)
                        second_largest_sim = sorted_tensor[:, 1]

                    # feature_visual(features, y_train_real[idx_real], visual_indices, rnd, tags, self.id)
                    if client_type == 1 or client_type == 0:  # easy noise client
                        # for i in range(self.args.n_classes):
                        #     if len(temp_idxs[i]) != 0:
                        #         pseudo_labels = torch.tensor([i] * len(temp_idxs[i]))
                        #         pseudo_targets = F.one_hot(pseudo_labels, num_classes=self.args.n_classes).numpy()
                        #         self.dataset.targets[temp_idxs[i]] = pseudo_targets
                        #         self.dataset.labels[temp_idxs[i]] = pseudo_labels.numpy()
                        # # re-label origin dataset
                        # self.local_dataset = DatasetSplit(self.dataset, self.idxs)
                        # self.ldr_train = DataLoader(
                        #     self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
                        # self.class_num_list = self.local_dataset.get_num_of_each_class(self.args)
                        # logging.info(f'client{self.id}:new_class_num{self.class_num_list}')
                        #
                        # # new DSS train subset
                        # self.temp_dataset = copy(self.dataset)
                        # # independent operation
                        # self.temp_dataset.targets = deepcopy(self.dataset.targets)
                        # self.temp_dataset.labels = deepcopy(self.dataset.labels)
                        # # construct train dataset
                        # self.local_temp_dataset = DatasetSplit(self.temp_dataset, self.temp_idxs)
                        # self.ldr_temp_train = DataLoader(
                        #     self.local_temp_dataset, batch_size=self.args.batch_size, shuffle=bool(len(self.local_temp_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
                        # self.temp_class_num_list = self.local_temp_dataset.get_num_of_each_class(self.args)
                        # logging.info(f'client{self.id}:new_class_num_train{self.temp_class_num_list}')


                        # w/o corr origin dataset version
                        self.temp_dataset = copy(self.dataset)
                        # self.noise_dataset = copy(self.dataset)
                        # self.noise_idxs = list(set(self.idxs)-set(self.temp_idxs))
                        # self.local_noise_dataset = DatasetSplit(self.args, self.noise_dataset, self.noise_idxs, name='yes')
                        # self.ldr_noise_train = DataLoader(
                        #     self.local_noise_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
                        # self.noise_class_num_list = self.local_noise_dataset.get_num_of_each_class(self.args)
                        # logging.info(f'client{self.id}:noise_class_num_train{self.noise_class_num_list}')

                        # independent operation
                        self.temp_dataset.targets = deepcopy(self.dataset.targets)
                        self.temp_dataset.labels = deepcopy(self.dataset.labels)
                        for i in range(self.args.n_classes):
                            if len(temp_idxs[i]) != 0:
                                pseudo_labels = torch.tensor([i] * len(temp_idxs[i]))
                                pseudo_targets = F.one_hot(pseudo_labels, num_classes=self.args.n_classes).numpy()
                                self.temp_dataset.targets[temp_idxs[i]] = pseudo_targets
                                self.temp_dataset.labels[temp_idxs[i]] = pseudo_labels.numpy()

                        # construct train dataset
                        self.local_temp_dataset = DatasetSplit(self.args, self.temp_dataset, self.temp_idxs, name=self.name)  # Preserve LIDC dict / ImageFolder tuple format.
                        self.ldr_temp_train = DataLoader(
                            self.local_temp_dataset, batch_size=self.args.batch_size, shuffle=bool(self.temp_idxs), num_workers=getattr(self.args, 'num_workers', 4))
                        self.temp_class_num_list = self.local_temp_dataset.get_num_of_each_class(self.args)
                        logging.info(f'client{self.id}:new_class_num_train{self.temp_class_num_list}')
                    else:
                        self.ldr_temp_train = DataLoader(
                            self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
                        self.temp_class_num_list = self.class_num_list
                        self.temp_idxs = self.idxs
            # if rnd >= 8:
            #     self.corr = 1
        else:   # corr
            corr_idxs = []
            corr_label = []
            if cum:
                # fix temp or not
                self.temp_dataset = copy(self.dataset)
                self.temp_dataset.targets = deepcopy(self.dataset.targets)
                self.temp_dataset.labels = deepcopy(self.dataset.labels)

                # label corr new dataset
                self.local_temp_dataset = DatasetSplit(self.args, self.temp_dataset, self.idxs)
                self.ldr_temp_train = DataLoader(
                    self.local_temp_dataset, batch_size=self.args.batch_size, shuffle=bool(len(self.local_temp_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
                self.temp_class_num_list = self.local_temp_dataset.get_num_of_each_class(self.args)
                logging.info(f'client{self.id}:new_class_num_train{self.temp_class_num_list}')

                net.eval()
                criterion = nn.CrossEntropyLoss(reduction='none')
                with torch.no_grad():   # forward
                    noisy = []
                    idx_real = []
                    for j, (idx, images, labels) in enumerate(self.ldr_temp_train):
                        idx_real.extend(idx.tolist())
                        noisy.extend([int(i + j * self.args.batch_size) for i, elem in enumerate(idx) if elem in noisy_idx])
                        images, labels = images.to(self.args.device), labels.to(self.args.device)
                        feature, logit = net(images)
                        loss = criterion(logit, labels)
                        if j == 0:
                            features = deepcopy(feature)
                            labs = deepcopy(labels)
                            logits = deepcopy(logit)
                            losses = deepcopy(loss)
                        else:
                            features = torch.cat((features, feature), dim=0)
                            labs = torch.cat((labs, labels), dim=0)
                            logits = torch.cat((logits, logit), dim=0)
                            losses = torch.cat((losses, loss), dim=0)
                    features = features.detach().cpu()
                    logits = logits.detach().cpu()
                    labs = labs.detach().cpu()
                    losses = losses.detach().cpu()
                    losses = losses.unsqueeze(1).numpy()
                    tags = torch.argmax(labs, dim=1)
                    probs = F.softmax(logits, dim=1)
                    probs = probs.float()

                    if rnd % 5 == 4:
                        index_map = {value: idx for idx, value in enumerate(idx_real)}
                        new_order = [index_map[value] for value in self.prob_idx]
                        probs_reordered = self.prev_prob[new_order]
                        self.prob_idx = idx_real
                        self.prev_prob = probs
                        probs_change = probs - probs_reordered
                        real_labels = torch.tensor(self.temp_dataset.labels[idx_real])
                        prob_change_label = compute_tensor_c(probs_change, real_labels, sim_glob)
                    else:
                        index_map = {value: idx for idx, value in enumerate(idx_real)}
                        new_order = [index_map[value] for value in self.prob_idx]
                        probs_reordered = self.prev_prob[new_order]
                        probs_change = probs - probs_reordered
                        real_labels = torch.tensor(self.temp_dataset.labels[idx_real])
                        prob_change_label = compute_tensor_c(probs_change, real_labels, sim_glob)

                    # sel corr sample
                    for i in range(self.args.n_classes):
                        matching_indices = []
                        for elem in torch.tensor(self.Ni_real[i]):
                            condition = (torch.tensor(idx_real) == elem)
                            indices = torch.where(condition)[0]
                            if indices.numel() > 0:
                                matching_indices.append(indices[0].item())
                        matching_indices = torch.tensor(matching_indices)
                        probs_reordered = probs[matching_indices]   # same order as self.Ni_real[i]
                        dir_p = probs_reordered - self.Ni_probs[i]
                        dir_p_abs = torch.abs(dir_p)
                        dir_p_sum = dir_p_abs.sum(dim=1, keepdim=True)
                        # dir gmm
                        gmm = GaussianMixture(n_components=2, random_state=i).fit(dir_p_sum)
                        gmm_pred = gmm.predict(dir_p_sum)
                        corr_class_idx = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                        corr_real_idx = torch.tensor(self.Ni_real[i])[corr_class_idx].tolist()
                        corr_idxs += corr_real_idx  # corr label i idx real
                        self.temp_idxs += corr_real_idx  # s2
                        corr_label += torch.argmax(dir_p, dim=1)[corr_class_idx].tolist()

                    ind = torch.full(torch.tensor(self.temp_idxs).shape, -1)
                    for i, elem in enumerate(torch.tensor(self.temp_idxs)):
                        match_indices = (torch.tensor(idx_real) == elem).nonzero()
                        if match_indices.numel() > 0:
                            ind[i] = match_indices[0]

                    # feature analysis
                    prototypes = torch.zeros(self.args.n_classes, features.size(1))
                    prototypes_noisy = torch.zeros(self.args.n_classes, features.size(1))
                    avg_dis = torch.zeros(self.args.n_classes)
                # sample selection
                    # find clean
                    max_values, argmax_indices = torch.max(probs, dim=1)
                    outlier_indices = []
                    outlier_indices2 = []
                    for i in range(self.args.n_classes):  # 按max idx mae gmm
                        class_idx1 = torch.nonzero(tags == i).squeeze()
                        class_idx5 = torch.where(argmax_indices == i)[0]
                        class_idx = torch.unique(torch.cat((class_idx1, class_idx5)))[
                            torch.isin(torch.unique(torch.cat((class_idx1, class_idx5))), class_idx1) & torch.isin(
                                torch.unique(torch.cat((class_idx1, class_idx5))),
                                class_idx5)]    # part of tags
                        mask = ~torch.isin(class_idx, ind)  # except s2
                        class_idx = class_idx[mask]

                        if len(class_idx) > 1:
                            gmm = GaussianMixture(n_components=2, random_state=i).fit(prob_change_label[class_idx])
                            gmm_pred = gmm.predict(prob_change_label[class_idx])
                            clean_class_idx = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[1])[0]
                            noise_class_idx = np.where(gmm_pred == np.argsort(gmm.means_.sum(1))[0])[0]
                            clean_class_idx = class_idx[clean_class_idx].tolist()
                            noise_class_idx = class_idx[noise_class_idx].tolist()
                        else:
                            clean_class_idx = []
                            noise_class_idx = class_idx.tolist()

                        Ni = list(set(class_idx1.tolist()) - set(clean_class_idx) - set(ind))
                        self.Ni_real[i] = torch.tensor(idx_real)[Ni].tolist()
                        self.Ni_probs[i] = probs[Ni]

                        if len(noise_class_idx) == 0 or len(class_idx) == 0:
                            self.noisy_proto_flag[i] = 0
                        outlier_indices.extend(clean_class_idx)
                        outlier_indices2.extend(noise_class_idx)
                        if len(clean_class_idx) != 0:
                            mean_features = torch.mean(features[clean_class_idx], dim=0)
                            prototypes[i] = mean_features
                        if len(noise_class_idx) != 0:
                            mean_noisy_features = torch.mean(features[noise_class_idx], dim=0)
                            prototypes_noisy[i] = mean_noisy_features

                        sel_idx = torch.tensor(idx_real)[clean_class_idx].tolist()
                        self.temp_idxs += sel_idx   # s1+s2

                        sim_loc = cosine_similarity_matrix(prototypes)
                        sorted_tensor, _ = torch.sort(sim_loc, dim=1, descending=True)
                        second_largest_sim = sorted_tensor[:, 1]

                        real_class_idx = torch.nonzero(torch.tensor(y_train_real[idx_real]) == i).squeeze().tolist()
                        if isinstance(real_class_idx, int):
                            real_class_idx = [real_class_idx]
                        # select_PR
                        count_idx = set(real_class_idx).intersection(set(clean_class_idx))
                        writer.add_scalar(f'client{self.id}/dual_select_P_of_class{i}',
                                          len(count_idx) / (len(clean_class_idx) + 0.00000001), rnd)
                        writer.add_scalar(f'client{self.id}/dual_select_R_of_class{i}',
                                          len(count_idx) / (len(real_class_idx) + 0.00000001), rnd)
                        # actual_w/o sel_PR
                        count_idx = set(real_class_idx).intersection(set(class_idx1.tolist()))
                        writer.add_scalar(f'client{self.id}/actual_P_of_class{i}',
                                          len(count_idx) / (len(class_idx1) + 0.00000001), rnd)
                        writer.add_scalar(f'client{self.id}/actual_R_of_class{i}',
                                          len(count_idx) / (len(real_class_idx) + 0.00000001), rnd)

                    if client_type == 1 or client_type == 0:  # corr temp label
                        for i in range(len(corr_idxs)):
                            pseudo_label = torch.tensor([corr_label[i]])
                            pseudo_targets = F.one_hot(pseudo_label, num_classes=self.args.n_classes).numpy()
                            self.temp_dataset.targets[corr_idxs[i]] = pseudo_targets
                            self.temp_dataset.labels[corr_idxs[i]] = pseudo_label.numpy()

                        # construct train dataset
                        self.local_temp_dataset = DatasetSplit(self.args, self.temp_dataset, self.temp_idxs)
                        self.ldr_temp_train = DataLoader(
                            self.local_temp_dataset, batch_size=self.args.batch_size, shuffle=bool(len(self.local_temp_dataset)), num_workers=getattr(self.args, 'num_workers', 4))
                        self.temp_class_num_list = self.local_temp_dataset.get_num_of_each_class(self.args)
                        logging.info(f'client{self.id}:new_class_num_train{self.temp_class_num_list}')
                    else:
                        self.ldr_temp_train = DataLoader(
                            self.local_dataset, batch_size=self.args.batch_size, shuffle=True, num_workers=getattr(self.args, 'num_workers', 4))
                        self.temp_class_num_list = self.class_num_list
                        self.temp_idxs = self.idxs
        net.cpu()
        torch.cuda.empty_cache()
        self.prototypes = prototypes
        self.prototypes_noisy = prototypes_noisy
        return sim_loc, second_largest_sim, avg_dis, prototypes, prototypes_noisy

    def PL_train(self, rnd, net, writer, netori, type, client_type, sim_mat, pos_pro=None, neg_pro=None):
        if type == 'normal':
            num_list = self.class_num_list
            ldr = self.ldr_train
            train_num = len(self.idxs)
        elif type == 'sel':
            num_list = self.temp_class_num_list
            ldr = self.ldr_temp_train
            train_num = len(self.temp_idxs)
        if train_num == 0:
            return net.state_dict(), 0.0, 0.0, 0
        net.train()
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # adjust_learning_rate(self.optimizer, rnd, self.args.end_epoch, self.lr)
        # train and update
        epoch_loss = []
        # criterion = nn.CrossEntropyLoss()
        criterion = LogitAdjust(cls_num_list=num_list)
        pro_loss = InfoNCE(negative_mode='paired', reduction='none')
        # pro_loss = InfoNCE(negative_mode='paired')
        s_loss = SupConLoss()
        ce_nl = nn.CrossEntropyLoss()
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            for j, (idx, images, labels) in enumerate(ldr):
                if len(idx) > 1:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    feature, logits = net(images)
                    probs = F.softmax(logits, dim=1)
                    probs = probs.float()
                    labels = labels.float()
                    if client_type == 0:    # clean clients
                        #alf
                        labels_nl = sim_labels(labels, sim_mat)
                        # InfoNCE loss
                        query = feature
                        tags = torch.argmax(labels, dim=1)
                        positive_key = pos_pro[tags]
                        negative_key = torch.zeros(len(idx), self.args.n_classes, feature.size(1))
                        for i in range(len(idx)):
                            temp = deepcopy(pos_pro)
                            if self.noisy_proto_flag[tags[i]] == 0:
                                sim_lab = sim_mat[tags[i]]
                                sim_lab[tags[i]] = float("-inf")
                                sim_lab = F.softmax(sim_lab * 10)
                                categorical = dist.Categorical(sim_lab)
                                new_tag = categorical.sample().item()
                                temp[tags[i]] = self.prototypes[new_tag]
                            else:
                                temp[tags[i]] = neg_pro[tags[i]]
                            negative_key[i] = deepcopy(temp)
                        positive_key = positive_key.to(self.args.device)
                        negative_key = negative_key.to(self.args.device)
                        loss = criterion(logits, labels)
                        # print('lw:', loss)
                        # input()
                        p_loss = pro_loss(query, positive_key, negative_key)
                        # print('lp:', p_loss)
                        # input()
                        # loss = loss + p_loss

                        # weighted ploss
                        n_class = torch.tensor(num_list).to(self.args.device)
                        weight = n_class[tags]
                        lossp = (1 - weight / torch.sum(n_class)) * p_loss
                        weight_ploss = torch.sum(lossp)/len(p_loss)
                        loss = loss + weight_ploss

                        # feature = F.normalize(feature, dim=1)
                        # loss = loss + s_loss(feature.unsqueeze(1), torch.argmax(labels, dim=1)) - 0.2*ce_nl(logits, labels_nl)
                        # loss = loss + s_loss(feature.unsqueeze(1), torch.argmax(labels, dim=1))
                        # print('l:', loss)
                        # input()

                    else:   # easy_noisy_clients
                        feature = F.normalize(feature, dim=1)
                        loss = criterion(logits, labels) + 0*s_loss(feature.unsqueeze(1), torch.argmax(labels, dim=1))
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    batch_loss.append(loss.item())
                    self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        d = model_dist(net.state_dict(), netori.state_dict())
        net.cpu()
        # self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean(), d, train_num

    def NL_train(self, rnd, net, writer, netori, type, client_type, sim_mat, new=False):
        if type == 'normal':
            num_list = self.class_num_list
            ldr = self.ldr_train
            train_num = len(self.idxs)
        elif type == 'sel':
            num_list = self.temp_class_num_list
            ldr = self.ldr_temp_train
            train_num = len(self.temp_idxs)
        elif type == 'adj':
            ldr = self.ldr_adjust_train
            train_num = len(self.adj_idx)
        if train_num == 0:
            return net.state_dict(), 0.0, 0.0, 0
        net.train()
        # cls_num_list = torch.cuda.FloatTensor(self.clean_class_num_list)
        # weight = cls_num_list / cls_num_list.sum()
        self.optimizer = torch.optim.Adam(
            net.parameters(), lr=self.lr, betas=(0.9, 0.999), weight_decay=5e-4)
        # adjust_learning_rate(self.optimizer, rnd, self.args.end_epoch, self.lr)
        # train and update
        epoch_loss = []
        criterion_pl = LogitAdjust(cls_num_list=num_list)
        ce_nl = nn.CrossEntropyLoss()
        s_loss = SupConLoss()
        criterion_nl = torch.nn.NLLLoss()
        sce = TruncatedLoss()
        for epoch in range(self.args.local_ep):
            print('local_epoch:', epoch)
            batch_loss = []
            for j, (idx, images, labels) in enumerate(ldr):
                if len(idx) > 1:
                    images, labels = images.to(self.args.device), labels.to(self.args.device)
                    feature, logits = net(images)
                    feature = F.normalize(feature, dim=1)
                    loss_sup = s_loss(feature.unsqueeze(1), torch.argmax(labels, dim=1))
                    if new:  # ALF
                        labels_nl = sim_labels(labels, sim_mat)
                        loss = criterion_pl(logits, labels) - 0.2*ce_nl(logits, labels_nl) + loss_sup
                        # loss = criterion_pl(logits, labels) + loss_sup
                    else:   # NL
                        labels_nl = randomize_labels(labels)
                        s_neg = torch.log(torch.clamp(1. - F.softmax(logits, -1), min=1e-5, max=1.))
                        loss_nl = criterion_nl(s_neg, torch.argmax(labels_nl, dim=1))
                        if client_type == 0:
                            loss = 0.5*loss_nl + 1*loss_sup
                        else:
                            loss = loss_nl
                    self.optimizer.zero_grad()
                    loss.backward()
                    self.optimizer.step()
                    batch_loss.append(loss.item())
                    self.iter_num += 1
            self.epoch = self.epoch + 1
            epoch_loss.append(np.array(batch_loss).mean())
            print(np.array(batch_loss).mean())
        d = model_dist(net.state_dict(), netori.state_dict())
        net.cpu()
        # self.optimizer.zero_grad()
        torch.cuda.empty_cache()
        return net.state_dict(), np.array(epoch_loss).mean(), d, train_num


def row_max_except_element(tensor, idx):
    # 将指定位置的元素设为负无穷大
    tensor[list(range(len(tensor))), idx] = float('-inf')
    # 将张量转换为浮点数类型
    tensor = tensor.to(torch.float32)
    # 求取每行除去指定位置元素外的最大值和位置
    row_max_except = torch.max(tensor, dim=1)
    return row_max_except

def row_random_noise_sample(tensor, idx, args):
    # print(idx)
    fake = []
    for i in range(len(idx)):
        prob = deepcopy(tensor[i])  # 获取当前行的概率列表
        prob[idx[i]] = 0  # 将对应元素的概率设为 0，确保与 real 中的元素不同
        # print(prob)
        if torch.sum(prob) == 0:    # 避免T太小导致除零
            if idx[i] == args.n_classes-1:
                fake.append(args.n_classes-2)
            elif idx[i] == 0:
                fake.append(1)
            else:
                random_number = random.choice([-1, 1])
                fake.append(idx[i] + random_number)
        else:
            prob /= torch.sum(prob)  # 将概率归一化，确保总和为 1
            # print(tensor[i])
            # print(idx[i])
            # print(prob)
            categorical = dist.Categorical(prob)  # 创建 Categorical 分布对象
            fake.append(categorical.sample().item())  # 从分布中采样生成 fake 数组的元素
    fake = np.array(fake)
    return fake


def row_aaai_noise_sample(tensor, idx, args):
    # print(idx)
    fake = []
    for i in range(len(idx)):
        prob = deepcopy(tensor[i])  # 获取当前行的概率列表
        prob[idx[i]] = 0  # 将对应元素的概率设为 0，确保与 real 中的元素不同
        fake.append(torch.argmax(prob).item())
    fake = np.array(fake)
    return fake


def mixup_data(x, y, alpha=1.0, use_cuda=True):
    '''Returns mixed inputs, pairs of targets, and lambda'''
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1

    batch_size = x.size()[0]
    if use_cuda:
        index = torch.randperm(batch_size, device=x.device)
    else:
        index = torch.randperm(batch_size)

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


def point_in_hull(point, hull, tolerance=1e-12):
    return all((np.dot(eq[:-1], point) + eq[-1] <= tolerance) for eq in hull.equations)


def randomize_labels(labels):
    n, c = labels.size()
    random_labels = torch.zeros_like(labels)

    for i in range(n):
        idx = torch.randint(0, c, (1,))  # 随机选择一个索引
        while idx.item() == torch.argmax(labels, dim=1)[i].item():
            idx = torch.randint(0, c, (1,))  # 随机选择一个索引
        one_hot = torch.zeros(c)
        one_hot[idx] = 1
        random_labels[i] = one_hot
    return random_labels


def sim_labels(labels, sim_mat):
    n, c = labels.size()
    random_labels = torch.zeros_like(labels)

    for i in range(n):
        pre_lab = torch.argmax(labels, dim=1)[i].item()
        sim_lab = sim_mat[pre_lab]
        sim_lab[pre_lab] = float("-inf")
        sim_lab = F.softmax(sim_lab*10)
        print(sim_lab)
        categorical = dist.Categorical(sim_lab)  # 创建 Categorical 分布对象
        new_lab = categorical.sample().item()  # 从分布中采样生成 fake 数组的元素
        one_hot = torch.zeros(c)
        one_hot[new_lab] = 1
        random_labels[i] = one_hot
    return random_labels
