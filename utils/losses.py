import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

# GCE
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

class TruncatedLoss(nn.Module):

    def __init__(self, q=0.7, k=0.5):
        super(TruncatedLoss, self).__init__()
        self.q = q
        self.k = k

    def forward(self, logits, targets, indexes, weight):    # targets:not one-hot
        weight = weight.to(logits.device)
        p = F.softmax(logits, dim=1)
        Yg = torch.gather(p, 1, torch.unsqueeze(targets, 1))
        loss = ((1 - (Yg ** self.q)) / self.q) * weight[indexes] - ((1 - (self.k ** self.q)) / self.q) * \
               weight[indexes]
        loss = torch.mean(loss)
        return loss

    def update_weight(self, logits, targets, indexes, weight):  # targets:not one-hot
        weight = weight.to(logits.device)
        p = F.softmax(logits, dim=1)
        Yg = torch.gather(p, 1, torch.unsqueeze(targets, 1))
        Lq = ((1 - (Yg ** self.q)) / self.q)
        Lqk = np.repeat(((1 - (self.k ** self.q)) / self.q), targets.size(0))
        Lqk = torch.as_tensor(Lqk, dtype=logits.dtype, device=logits.device)
        Lqk = torch.unsqueeze(Lqk, 1)

        condition = torch.gt(Lqk, Lq)
        weight[indexes] = condition.to(dtype=weight.dtype)
        return weight

# SCE
class SCELoss(torch.nn.Module):
    def __init__(self, alpha, beta, num_classes):
        super(SCELoss, self).__init__()
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.alpha = alpha
        self.beta = beta
        self.num_classes = num_classes
        # self.cross_entropy = torch.nn.CrossEntropyLoss()
        self.cross_entropy = LogitAdjust(cls_num_list=self.num_classes)

    def forward(self, pred, labels):
        # CCE(logits, labels) before softmax/one-hot
        ce = self.cross_entropy(pred, labels)
        # RCE
        pred = F.softmax(pred, dim=1)
        pred = torch.clamp(pred, min=1e-7, max=1.0)
        labels = torch.clamp(labels, min=1e-4, max=1.0)
        rce = (-1*torch.sum(pred * torch.log(labels), dim=1))

        # Loss
        loss = self.alpha * ce + self.beta * rce.mean()
        return loss


# ELR
class elr_loss(nn.Module):
    def __init__(self, num_examp, num_classes=10, lamda=3, beta=0.7):
        r"""Early Learning Regularization.
        Parameters
        * `num_examp` Total number of training examples.
        * `num_classes` Number of classes in the classification problem.
        * `lamda` Regularization strength; must be a positive float, controling the strength of the ELR.
        * `beta` Temporal ensembling momentum for target estimation.
        """

        super(elr_loss, self).__init__()
        self.num_classes = num_classes
        self.register_buffer('target', torch.zeros(num_examp, self.num_classes))
        self.beta = beta
        self.lamda = lamda

    def forward(self, index, output, label):
        r"""Early Learning Regularization.
         Args
         * `index` Training sample index, due to training set shuffling, index is used to track training examples in different iterations.
         * `output` Model's logits, same as PyTorch provided loss functions.
         * `label` Labels, same as PyTorch provided loss functions.
         """

        if self.target.device != output.device:
            self.target = self.target.to(output.device)
        index = index.to(output.device)
        y_pred = F.softmax(output, dim=1)
        y_pred = torch.clamp(y_pred, 1e-4, 1.0 - 1e-4)
        y_pred_ = y_pred.data.detach()
        self.target[index] = self.beta * self.target[index] + (1 - self.beta) * (
                    (y_pred_) / (y_pred_).sum(dim=1, keepdim=True))
        ce_loss = F.cross_entropy(output, label)
        elr_reg = ((1 - (self.target[index] * y_pred).sum(dim=1)).log()).mean()
        final_loss = ce_loss + self.lamda * elr_reg
        return final_loss

# divide-mix
class NegEntropy(object):   # divide-mix warm-up loss term
    def __call__(self, outputs):
        probs = torch.softmax(outputs, dim=1)
        return torch.mean(torch.sum(probs.log()*probs, dim=1))


class SemiLoss(object):
    def __call__(self, outputs_x, targets_x, outputs_u, targets_u, epoch, warm_up):
        probs_u = torch.softmax(outputs_u, dim=1)

        Lx = -torch.mean(torch.sum(F.log_softmax(outputs_x, dim=1) * targets_x, dim=1))
        Lu = torch.mean((probs_u - targets_u)**2)

        return Lx, Lu, linear_rampup(epoch,warm_up)


def linear_rampup(current, warm_up, rampup_length=16):
    current = np.clip((current-warm_up) / rampup_length, 0.0, 1.0)
    return 25*float(current)