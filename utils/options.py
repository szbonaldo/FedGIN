import argparse
from pathlib import Path


def args_parser():
    parser = argparse.ArgumentParser()

    # Paths in the release copy; no dataset is redistributed.
    parser.add_argument('--data-root', type=str, default=None,
                        help='LIDC or LIMUC root; default ./data/<dataset>')
    parser.add_argument('--checkpoint', type=str, default=None,
                        help='state_dict path required for --train 0')
    # system setting
    parser.add_argument('--deterministic', type=int, default=1,
                        help='whether use deterministic training')
    parser.add_argument('--seed', type=int, default=1041, help='random seed2023,1037')
    parser.add_argument('--gpu', type=str, default='0', help='GPU to use')

    # basic setting
    parser.add_argument('--runs', type=int, default=1, help='training seed')
    parser.add_argument('--output-dir', '--output_dir', default=None, type=str,
                        help='experiment output folder; defaults to the original automatic path')
    parser.add_argument('--exp', type=str,
                        default='Fedtry2', help='Fedtry2 is the FedGIN implementation')
    parser.add_argument('--dataset', type=str,
                        default='LIDC', help='dataset name')
    parser.add_argument('--model', type=str,
                        default='Resnet18', help='model name')
    parser.add_argument('--batch_size', type=int,
                        default=32, help='batch_size per gpu')
    parser.add_argument('--feature_dim', type=int,
                        default=512, help='feature_dim of ResNet18')
    parser.add_argument('--base_lr', type=float, default=1e-4,
                        help='base learning rate,ICH=3e-5,vit=3e-6')
    parser.add_argument('--pretrained', type=int, default=1)
    parser.add_argument('--train', type=int, choices=[0, 1], default=1)

    # for FL
    parser.add_argument('--n_clients', type=int, default=20,
                        help='number of users')
    parser.add_argument('--n_classes', type=int, default=6,
                        help='number of classes')
    parser.add_argument('--iid', type=int, default=0, help="i.i.d. or non-i.i.d.")
    parser.add_argument('--alpha_dirichlet', type=float,
                        default=10, help='parameter for non-iid')
    parser.add_argument('--local_ep', type=int, default=1, help='local epoch')
    parser.add_argument('--end_epoch', type=int, default=200, help='global epoch')

    # CG: seven fixed marker clients, original train/val/test CSV splits.
    parser.add_argument('--cg-root', type=str, default='./data/CrowdGleason',
                        help='CG image root containing train/, val/, test/')
    parser.add_argument('--cg-label-dir', type=str, default=None,
                        help='CG CSV directory; default <cg-root>/labels')

    # LIDC only: reference/noise from reader ratings; other datasets keep their original noise path.
    parser.add_argument('--lidc-meta-csv', '--lidc_meta_csv', dest='lidc_meta_csv',
                        default=None, type=str)
    parser.add_argument('--lidc-noise-rate', '--lidc_noise_rate', dest='lidc_noise_rate',
                        default=0.27, type=float,
                        help='fraction of ALL LIDC training slices replaced by a disagreeing reader vote')

    parser.add_argument('--lidc-exclude-normal', '--lidc_exclude_normal',
                        type=int, choices=[0, 1], default=0,
                        help='LIDC only: remove clean samples from all splits; train true 5-class grades 1..5')

    # noise setting
    parser.add_argument('--level_n_system', type=float, default=0.8, help="fraction of noisy clients")
    parser.add_argument('--level_n_lowerb', type=float, default=0.2, help="lower bound of noise level")
    parser.add_argument('--level_n_upperb', type=float, default=0.54, help="upper bound of noise level")

    # LIMUC only: distribute expected noise distances evenly across clients.
    parser.add_argument('--gaussian-client-sampling', type=str, default='distance_uniform',
                        choices=['distance_uniform', 'sigma_uniform'],
                        help='LIMUC: calibrate uniformly spaced expected distances, or sample sigma uniformly')
    parser.add_argument('--gaussian-sigma-min', type=float, default=0.5,
                        help='LIMUC Gaussian OLN: minimum actual standard deviation')
    parser.add_argument('--gaussian-sigma-max', type=float, default=7.0,
                        help='LIMUC Gaussian OLN: maximum actual standard deviation')

    parser.add_argument('--gaussian-reference-csv', type=str, default=None,
                        help='LIMUC only: keep reference client noise rates and approximately match conditional expected mean distances; clean partitions are unchanged')

    # noro
    parser.add_argument('--s1', type=int, default=10, help='stage 1 rounds')
    parser.add_argument('--begin', type=int, default=20, help='ramp up begin')
    parser.add_argument('--end', type=int, default=250, help='ramp up end')
    parser.add_argument('--a', type=float, default=0.8, help='a')
    parser.add_argument('--warm', type=int, default=1)

    # Corr
    parser.add_argument('--T1', type=int, default=20, help='stage 1 rounds')
    parser.add_argument('--T2', type=int, default=280, help="rounds of training in fine_tuning stage")
    parser.add_argument('--T3', type=int, default=200, help="rounds of training in usual training stage")
    parser.add_argument('--correction', type=int, default=1, help='stage 1/2 corr?')
    parser.add_argument('--relabel_ratio', type=float, default=0.1, help="proportion of relabeled samples among selected noisy samples")
    parser.add_argument('--confidence_thres', type=float, default=0.5, help="threshold of model's confidence on each sample")
    parser.add_argument('--fine_tuning', type=int, default=1, help='stage 2?')
    parser.add_argument('--clean_set_thres', type=float, default=0.3,
                        help="threshold of estimated noise level to filter 'clean' set used in fine-tuning stage")
    parser.add_argument('--frac2', type=float, default=1,
                        help="fration of selected clients in fine-tuning and usual training stage")

    # Fedtry2 / FedGIN only. Other methods retain their original options.
    parser.add_argument('--fedgin-warm-rounds', type=int, default=10,
                        help='Fedtry2 warm-up communication rounds')
    parser.add_argument('--fedgin-rss-interval', type=int, default=5,
                        help='Fedtry2 prediction-cache / sample-selection interval')
    # RSS ablation: change only the score; keep the original per-class two-component GMM.
    parser.add_argument('--fedgin-rss-score', choices=['growth', 'margin'], default='growth',
                        help='Fedtry2 RSS score: original relation-weighted growth or smoothed label margin')
    parser.add_argument('--fedgin-rss-beta', type=float, default=0.25,
                        help='margin only: previous RSS prediction weight in [0,1]; 0 uses current predictions')
    parser.add_argument('--fedgin-scl', type=int, choices=[0, 1], default=1)
    parser.add_argument('--fedgin-kd', type=int, choices=[0, 1], default=1)
    parser.add_argument('--fedgin-war', type=int, choices=[0, 1], default=1)
    parser.add_argument('--fedgin-scl-weight', type=float, default=1.0)
    parser.add_argument('--fedgin-kd-weight', type=float, default=1.0)
    parser.add_argument('--fedgin-war-weight', type=float, default=1.0,
                        help='paper beta=1; SCL/KD unit weights follow original unweighted terms')

    # try
    parser.add_argument('--warm_epoch', type=int, default=20, help='warm epoch')
    parser.add_argument('--second_epoch', type=int, default=600, help='warm epoch')
    parser.add_argument('--third_epoch', type=int, default=600, help='warm epoch')
    parser.add_argument('--cont_epoch', type=int, default=490, help='warm epoch')
    args = parser.parse_args()
    if args.data_root is None:
        args.data_root = str(Path('data') / ('LIDC-IDRI' if args.dataset == 'LIDC' else args.dataset))
    if args.lidc_meta_csv is None:
        args.lidc_meta_csv = str(Path(args.data_root) / 'data' / 'Meta' / 'meta_info.csv')
    if args.cg_label_dir is None:
        args.cg_label_dir = str(Path(args.cg_root) / 'labels')
    if not args.train and not args.checkpoint:
        parser.error('--train 0 requires --checkpoint PATH')
    if args.dataset.lower() in ('cg', 'crowdgleason'):
        args.dataset = 'CG'
        args.n_clients = args.num_users = 7
        args.n_classes = 4
        args.input_channel = 3
    if args.exp == 'Fedtry2' and not 0.0 <= args.fedgin_rss_beta <= 1.0:
        parser.error('--fedgin-rss-beta must be in [0,1]')
    if args.dataset == 'LIMUC' and not 0.0 < args.gaussian_sigma_min < args.gaussian_sigma_max < float('inf'):
        parser.error('LIMUC requires 0 < --gaussian-sigma-min < --gaussian-sigma-max < infinity')
    if args.gaussian_reference_csv:
        if args.dataset != 'LIMUC':
            parser.error('--gaussian-reference-csv is only supported for LIMUC')
        if args.gaussian_client_sampling != 'distance_uniform':
            parser.error('--gaussian-reference-csv requires --gaussian-client-sampling distance_uniform')
    if args.dataset == 'LIDC' and args.lidc_exclude_normal:
        args.n_classes = 5
    return args
