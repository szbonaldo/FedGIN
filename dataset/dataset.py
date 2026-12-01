import os
from copy import deepcopy

import numpy as np
import torchvision
from torchvision.datasets import ImageFolder
from torchvision.transforms import transforms

from dataset.all_dataset import ChestXray14, ICH, ISIC, Adience, EyePACS, IDRID, APTOS, LIDC
from utils.FixMatch import RandAugmentMC
from utils.sampling import iid_sampling, non_iid_dirichlet_sampling


def get_dataset(args):
    os.makedirs('iid-dictusers', exist_ok=True)
    os.makedirs('non-iid-dictusers', exist_ok=True)
    if args.dataset == 'CG':
        from .crowdgleason import build_crowdgleason
        return build_crowdgleason(args)

    if args.dataset == "ChestXray14":
        root = "./legacy_data/multilabel/onehot-label-PA.csv"
        args.n_classes = 8
        args.n_clients = 8
        args.num_users = args.n_clients
        args.input_channel = 3

        # normalize = transforms.Normalize([0.498, 0.498, 0.498],
        #                                  [0.228, 0.228, 0.228])
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        if args.exp == 'FedAVG':
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize,
            ])
            train_dataset = ChestXray14(root, "train", train_transform)
            test_dataset = ChestXray14(root, "test", test_transform)


    elif args.dataset == "ICH":
        root = "./legacy_data/ICH_stage2/ICH_stage2/data25k.csv"
        args.n_classes = 5
        args.input_channel = 3
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        if args.exp == 'FedAVG':
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize,
            ])
            train_dataset = ICH(root, "train", train_transform)
            test_dataset = ICH(root, "test", test_transform)
    elif args.dataset == "ISIC":
        root = "./legacy_data/ICH_stage2/ICH_stage2/data25k.csv"
        # args.n_classes = 8
        args.n_classes = 2
        args.input_channel = 3
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        if args.exp == 'FedAVG':
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize,
            ])
            train_dataset = ISIC(root, "train", train_transform)
            test_dataset = ISIC(root, "valid", test_transform)

    elif args.dataset == "Adience":
        root = "./legacy_data/ICH_stage2/ICH_stage2/data25k.csv"
        args.n_classes = 8
        args.input_channel = 3
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        if args.exp == 'FedAVG' or args.exp == 'FedNoRo' or args.exp == 'FedCorr' or args.exp == 'Fedtry' or args.exp == 'FedGCE' or args.exp == 'FedSCE' or args.exp == 'FedELR' or args.exp == 'FedDivideMix' or args.exp == 'FedDiv' or args.exp == 'FedLSR' or args.exp == 'FedRN' or args.exp == 'FedELC' or args.exp == 'FedES':
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize,
            ])
            train_dataset = Adience(root, "train", train_transform)
            val_dataset = Adience(root, "valid", test_transform)
            test_dataset = Adience(root, "test", test_transform)

    elif args.dataset == "EyePACS":
        root = "./legacy_data/ICH_stage2/ICH_stage2/data25k.csv"
        args.n_classes = 5
        args.input_channel = 3
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        if args.exp == 'FedAVG' or args.exp == 'FedNoRo' or args.exp == 'FedCorr' or args.exp == 'Fedtry' or args.exp == 'FedGCE' or args.exp == 'FedSCE' or args.exp == 'FedELR' or args.exp == 'FedDivideMix' or args.exp == 'FedDiv' or args.exp == 'FedLSR' or args.exp == 'FedRN' or args.exp == 'FedELC' or args.exp == 'FedES':
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize,
            ])
            train_dataset = EyePACS(root, "train", train_transform)
            val_dataset = EyePACS(root, "valid", test_transform)
            test_dataset = EyePACS(root, "test", test_transform)

    elif args.dataset == "LIDC":
        args.n_classes = 5 if getattr(args, 'lidc_exclude_normal', 0) else 6
        args.input_channel = 3
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        train_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize,
        ])
        test_transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize,
        ])
        # Load reader metadata once; train/valid/test all use the same clean reference rule.
        from .lidc_labels import load_metadata
        lidc_metadata = load_metadata(args.lidc_meta_csv, args.seed)
        lidc_kwargs = dict(data_root=args.data_root, seed=args.seed, meta_csv=args.lidc_meta_csv, metadata=lidc_metadata,
                           exclude_normal=bool(getattr(args, 'lidc_exclude_normal', 0)))
        train_dataset = LIDC("train", train_transform, **lidc_kwargs)
        val_dataset = LIDC("valid", test_transform, **lidc_kwargs)
        test_dataset = LIDC("test", test_transform, **lidc_kwargs)

    elif args.dataset == "IDRID":
        root = "./legacy_data/ICH_stage2/ICH_stage2/data25k.csv"
        args.n_classes = 5
        args.input_channel = 3
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        if args.exp == 'FedAVG' or args.exp == 'FedNoRo' or args.exp == 'FedCorr' or args.exp == 'Fedtry' or args.exp == 'FedGCE' or args.exp == 'FedSCE' or args.exp == 'FedELR' or args.exp == 'FedDivideMix' or args.exp == 'FedDiv' or args.exp == 'FedLSR' or args.exp == 'FedRN' or args.exp == 'FedELC' or args.exp == 'FedES':
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize,
            ])
            train_dataset = IDRID(root, "train", train_transform)
            val_dataset = IDRID(root, "valid", test_transform)
            test_dataset = IDRID(root, "test", test_transform)
    elif args.dataset == "APTOS2019":
        root = "./legacy_data/ICH_stage2/ICH_stage2/data25k.csv"
        args.n_classes = 5
        args.input_channel = 3
        normalize = transforms.Normalize([0.485, 0.456, 0.406],
                                         [0.229, 0.224, 0.225])
        if args.exp == 'FedAVG' or args.exp == 'FedNoRo' or args.exp == 'FedCorr' or args.exp == 'Fedtry' or args.exp == 'FedGCE' or args.exp == 'FedSCE' or args.exp == 'FedELR' or args.exp == 'FedDivideMix' or args.exp == 'FedDiv' or args.exp == 'FedLSR' or args.exp == 'FedRN' or args.exp == 'FedELC' or args.exp == 'FedES':
            train_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
                transforms.RandomHorizontalFlip(),
                transforms.ToTensor(),
                normalize,
            ])
            test_transform = transforms.Compose([
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                normalize,
            ])
            train_dataset = APTOS(root, "train", train_transform)
            val_dataset = APTOS(root, "valid", test_transform)
            test_dataset = APTOS(root, "test", test_transform)
    elif args.dataset == "ISUP":
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ])
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])
        train_dataset = CustomImageFolder(root='/data/Ordinal_datasets/ISUP/train', transform=transform_train)
        val_dataset = CustomImageFolder(root='/data/Ordinal_datasets/ISUP/valid', transform=transform_test)
        test_dataset = CustomImageFolder(root='/data/Ordinal_datasets/ISUP/test', transform=transform_test)
        setattr(train_dataset, 'labels', np.array(deepcopy(train_dataset.targets)))
        setattr(train_dataset, 'targets', np.eye(np.max(train_dataset.labels) + 1)[train_dataset.labels])

        setattr(val_dataset, 'labels', deepcopy(val_dataset.targets))
        setattr(val_dataset, 'targets', np.eye(np.max(val_dataset.labels) + 1)[val_dataset.labels])

        setattr(test_dataset, 'labels', np.array(deepcopy(test_dataset.targets)))
        setattr(test_dataset, 'targets', np.eye(np.max(test_dataset.labels) + 1)[test_dataset.labels])

    elif args.dataset == "f17k":
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ])
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])
        train_dataset = CustomImageFolder(root='./data/Ordinal_datasets/organized_fitzpatrick/train', transform=transform_train)
        val_dataset = CustomImageFolder(root='./data/Ordinal_datasets/organized_fitzpatrick/valid', transform=transform_test)
        test_dataset = CustomImageFolder(root='./data/Ordinal_datasets/organized_fitzpatrick/test', transform=transform_test)
        setattr(train_dataset, 'labels', np.array(deepcopy(train_dataset.targets)))
        setattr(train_dataset, 'targets', np.eye(np.max(train_dataset.labels) + 1)[train_dataset.labels])

        setattr(val_dataset, 'labels', np.array(deepcopy(val_dataset.targets)))
        setattr(val_dataset, 'targets', np.eye(np.max(val_dataset.labels) + 1)[val_dataset.labels])

        setattr(test_dataset, 'labels', np.array(deepcopy(test_dataset.targets)))
        setattr(test_dataset, 'targets', np.eye(np.max(test_dataset.labels) + 1)[test_dataset.labels])

    elif args.dataset == "knee":
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ])
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])
        train_dataset = CustomImageFolder(root='./data/Ordinal_datasets/kneeKL224/train', transform=transform_train)
        val_dataset = CustomImageFolder(root='./data/Ordinal_datasets/kneeKL224/val', transform=transform_test)
        test_dataset = CustomImageFolder(root='./data/Ordinal_datasets/kneeKL224/test', transform=transform_test)
        setattr(train_dataset, 'labels', np.array(deepcopy(train_dataset.targets)))
        setattr(train_dataset, 'targets', np.eye(np.max(train_dataset.labels) + 1)[train_dataset.labels])

        setattr(val_dataset, 'labels', np.array(deepcopy(val_dataset.targets)))
        setattr(val_dataset, 'targets', np.eye(np.max(val_dataset.labels) + 1)[val_dataset.labels])

        setattr(test_dataset, 'labels', np.array(deepcopy(test_dataset.targets)))
        setattr(test_dataset, 'targets', np.eye(np.max(test_dataset.labels) + 1)[test_dataset.labels])

    elif args.dataset == "LIMUC":
        normalize = transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        transform_train = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.RandomAffine(degrees=10, translate=(0.02, 0.02)),
            transforms.RandomHorizontalFlip(),
            transforms.ToTensor(),
            normalize
        ])
        transform_test = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            normalize
        ])
        train_dataset = CustomImageFolder(root=os.path.join(args.data_root, 'train'), transform=transform_train)
        val_dataset = CustomImageFolder(root=os.path.join(args.data_root, 'val'), transform=transform_test)
        test_dataset = CustomImageFolder(root=os.path.join(args.data_root, 'test'), transform=transform_test)
        setattr(train_dataset, 'labels', np.array(deepcopy(train_dataset.targets)))
        setattr(train_dataset, 'targets', np.eye(np.max(train_dataset.labels) + 1)[train_dataset.labels])

        setattr(val_dataset, 'labels', np.array(deepcopy(val_dataset.targets)))
        setattr(val_dataset, 'targets', np.eye(np.max(val_dataset.labels) + 1)[val_dataset.labels])

        setattr(test_dataset, 'labels', np.array(deepcopy(test_dataset.targets)))
        setattr(test_dataset, 'targets', np.eye(np.max(test_dataset.labels) + 1)[test_dataset.labels])
    else:
        exit("Error: unrecognized dataset")

    n_train = len(train_dataset)
    y_train = np.array(train_dataset.targets)
    y_train = np.array(train_dataset.labels)
    assert n_train == len(y_train)
    print(n_train)

    # Filter/remap any existing six-class membership before using five-class indices.
    if args.dataset == 'LIDC' and getattr(args, 'lidc_exclude_normal', 0):
        from .lidc_labels import fiveclass_partitions
        dict_users = fiveclass_partitions(args, train_dataset, iid_sampling, non_iid_dirichlet_sampling)
        return train_dataset, val_dataset, test_dataset, dict_users

    # Load or Generate 'dict_users'
    if args.iid == 0:   # non-iid
        if os.path.exists(f"non-iid-dictusers/{str(args.dataset)+'_'+str(args.seed)+'_'+str(args.n_clients)+'_'+str(args.alpha_dirichlet)}.npy"):
            dict_users = np.load(f"non-iid-dictusers/{str(args.dataset)+'_'+str(args.seed)+'_'+str(args.n_clients)+'_'+str(args.alpha_dirichlet)}.npy", allow_pickle=True).item()
        else:
            dict_users = non_iid_dirichlet_sampling(y_train, args.n_classes, 1.0, args.n_clients, seed=args.seed, alpha_dirichlet=args.alpha_dirichlet)
        if args.dataset == 'LIMUC':
            # Concurrent four-GPU runs must not read a partially written split.
            os.makedirs('non-iid-dictusers', exist_ok=True)
            partition_path = f"non-iid-dictusers/{args.dataset}_{args.seed}_{args.n_clients}_{args.alpha_dirichlet}.npy"
            temporary_path = partition_path + f'.{os.getpid()}.tmp'
            try:
                with open(temporary_path, 'wb') as handle:
                    np.save(handle, dict_users, allow_pickle=True)
                os.replace(temporary_path, partition_path)
            finally:
                if os.path.exists(temporary_path):
                    os.remove(temporary_path)
        else:
            np.save(f"non-iid-dictusers/{str(args.dataset)+'_'+str(args.seed)+'_'+str(args.n_clients)+'_'+str(args.alpha_dirichlet)}.npy", dict_users, allow_pickle=True)
    else:
        if os.path.exists(f"iid-dictusers/{str(args.dataset)+'_'+str(args.seed)+'_'+str(args.n_clients)}.npy"):
            dict_users = np.load(f"iid-dictusers/{str(args.dataset)+'_'+str(args.seed)+'_'+str(args.n_clients)}.npy", allow_pickle=True).item()
        else:
            dict_users = iid_sampling(n_train, args.n_clients, args.seed)
            np.save(f"iid-dictusers/{str(args.dataset)+'_'+str(args.seed)+'_'+str(args.n_clients)}.npy", dict_users, allow_pickle=True)
    return train_dataset, val_dataset, test_dataset, dict_users\


class CustomImageFolder(ImageFolder):
    def __init__(self, root, transform=None):
        super(CustomImageFolder, self).__init__(root, transform)

    def __getitem__(self, index1):
        path1 = self.samples[index1][0]
        label1 = self.targets[index1]
        img1 = self.loader(path1)
        if self.transform is not None:
            img1 = self.transform(img1)
        return img1, label1


