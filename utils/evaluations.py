import logging
import os
import random
from copy import deepcopy

import matplotlib
import numpy as np

import torch
import torch.optim
matplotlib.use('Agg')
from matplotlib import pyplot as plt

from torch.utils.data import DataLoader
from sklearn.manifold import TSNE
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score, confusion_matrix, recall_score, roc_curve, auc
from sklearn.metrics import average_precision_score
from utils.multilabel_metrixs import Recall, Hamming_Loss, F1Measure, Precision, BACC

def globaltest(rnd, net, test_dataset, args, name=1):
    net.eval()
    test_loader = DataLoader(dataset=test_dataset, batch_size=args.batch_size, shuffle=False, num_workers=4)
    pred = np.array([])

    with torch.no_grad():
        for j, samples in enumerate(test_loader):
            # if name:
            #     images = samples[0].to(args.device)
            #     labels = samples[1].to(args.device)
            # else:
            #     images = samples['image'].to(args.device)
            #     labels = samples['target'].to(args.device)
            if isinstance(samples, dict):
                images, labels = samples['image'], samples['target']
            else:
                images, labels = samples[0], samples[1]
            images, labels = images.to(args.device), labels.to(args.device)
            if labels.ndim == 1:
                labels = torch.nn.functional.one_hot(labels.long(), num_classes=args.n_classes).float()
            # print('ok')
            # print(images)
            feature, outputs = net(images)
            # print(outputs)
            # cache = get_local.cache
            # attention_maps = cache['Attention.forward.attn_wodp']
            # print(len(attention_maps))
            # if j == 0:
            #     for i in range(12):
            #         visualize_heads(rnd, attn_maps[i][0].detach().cpu(), cols=4, batch=j, layer=i)
            # # CORAL test
            # coral_outputs = torch.sigmoid(outputs)
            # predicted_labels = proba_to_label(coral_outputs).float()
            # pred = np.concatenate([pred, predicted_labels.detach().cpu().numpy()], axis=0)

            # simple test
            _, predicted = torch.max(outputs.data, 1)
            pred = np.concatenate([pred, predicted.detach().cpu().numpy()], axis=0)
            if j==0:
                features = deepcopy(feature)
                tags = deepcopy(labels)
            else:
                features = torch.cat((features, feature), dim=0)
                tags = torch.cat((tags, labels), dim=0)
        features = features.detach().cpu()
        tags = tags.detach().cpu()
        tags = torch.argmax(tags, dim=1)
        feature_visual(features, tags, rnd=0)
    return pred


def MAE(labels, preds, args):
    micro_mae = 0
    for c in range(args.n_classes):
        indice = np.where(labels == c)[0]
        labels_class = labels[indice]
        preds_class = preds[indice]
        micro_mae += np.sum(np.absolute(labels_class-preds_class))/len(indice)
    return np.sum(np.absolute(labels-preds))/len(labels), micro_mae/args.n_classes


def feature_visual(X, y, rnd, sel_idx=None, noisy_idx=None, id=None):
    # 使用 t-SNE 将特征向量降维到 2 维
    tsne = TSNE(n_components=2, perplexity=30, init="pca", learning_rate="auto", random_state=42)
    X_tsne = tsne.fit_transform(X)

    # partial visual
    array = list(range(len(y)))
    partial_idx = random.sample(array, int(1.0*len(y)))
    partial_idx = set(partial_idx)

    # 获取不同标签的唯一值
    unique_labels = np.unique(y)

    # 创建一个颜色字典，将每个标签映射到不同的颜色
    label_colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)+len(unique_labels)))

    # 绘制散点图，每个点表示一个样本，颜色表示其标签
    fig = plt.figure(figsize=(8, 8))
    for i, label in enumerate(unique_labels):
        # plt.subplot(1, 2, 1)
        mask = (y == label)
        # partial visual
        true_indices = torch.nonzero(torch.tensor(mask)).squeeze()
        mask = np.array(list(partial_idx & set(true_indices.numpy())))
        plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1], s=8, alpha=0.6, color=label_colors[i], label=label)

        # plt.subplot(1, 2, 2)
        # # plt.scatter(X_tsne[mask, 0], X_tsne[mask, 1], color=label_colors[i], label=label)
        # sel_mask = np.array(list(partial_idx & set(true_indices.numpy()) & set(sel_idx[label])))
        # plt.scatter(X_tsne[sel_mask, 0], X_tsne[sel_mask, 1], color=label_colors[label], label=label)
    # if noisy_idx is not None:
    #     plt.subplot(1, 2, 1)
    #     noisy_idx = np.array(list(partial_idx & set(noisy_idx)))
    #     plt.scatter(X_tsne[noisy_idx, 0], X_tsne[noisy_idx, 1], color=label_colors[np.array(y)[noisy_idx]], marker='s')
    #     plt.subplot(1, 2, 2)
    #     plt.scatter(X_tsne[noisy_idx, 0], X_tsne[noisy_idx, 1], color=label_colors[np.array(y)[noisy_idx]], marker='s')
    # plt.subplot(1, 2, 1)
    plt.xlabel('t-SNE Dimension 1')
    plt.ylabel('t-SNE Dimension 2')
    plt.legend()
    # plt.subplot(1, 2, 2)
    # plt.xlabel('t-SNE Dimension 1')
    # plt.ylabel('t-SNE Dimension 2')
    # plt.legend()

    # plt.show()
    # fig.savefig(f'fig/client{id}_rnd{rnd}')
    os.makedirs('fig', exist_ok=True)
    fig.savefig(f'fig/rebuttal')
    plt.close(fig)
