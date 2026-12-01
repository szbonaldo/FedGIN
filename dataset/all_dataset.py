import ast
import logging
import os
import pickle
import random
import time
from copy import deepcopy

import numpy as np
from PIL import Image
import pandas as pd

import torch
from torch.utils.data import Dataset


class ChestXray14(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "test"]
        csv_file = os.path.join("./legacy_data/multilabel/", self.mode + "_dataset_8class.csv")
        self.file = pd.read_csv(csv_file)

        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id)

        if self.transform is not None:
            if isinstance(self.transform, tuple):
                image1 = self.transform[0](image)
                image2 = self.transform[1](image)
                return {"image_aug_1": image1,
                        "image_aug_2": image2,
                        "target": target,
                        "index": index,
                        "image_id": image_id}
            else:
                image = self.transform(image)
                return {"image": image,
                        "target": target,
                        "index": index,
                        "image_id": image_id}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("./legacy_data/ChestXray14/images/image/", image_id)
        image = Image.open(image_path).convert("RGB")
        return image


class ICH(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "test"]
        csv_file = os.path.join("./legacy_data/ICH_stage2/ICH_stage2/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)

        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("./legacy_data/ICH_stage2/ICH_stage2/png185k_512/", image_id)
        image = Image.open(image_path).convert("RGB")
        return image

class ISIC(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid"]
        csv_file = os.path.join("./legacy_data/ISIC_2019_Training_Input/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)

        self.image_list = self.file["image"].values
        self.targets = self.file.iloc[0:, 1:-1].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)
        self.targets = self.file.iloc[0:, 1:3].values.astype(np.float32)
        for i in range(len(self.labels)):
            if self.labels[i] in [1,3,4,5,6]:
                self.targets[i] = [1., 0.]  # benign
            else:
                self.targets[i] = [0., 1.]  # malignant
        self.labels = np.argmax(self.targets, axis=1)
        # print(self.targets)

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index]+'.jpg', self.targets[index]
        image = self.read_image(image_id)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("./legacy_data/ISIC_2019_Training_Input/", image_id)
        image = Image.open(image_path)
        return image


class Adience(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]

        import h5py  # Optional: legacy Adience loader.
        self.dataset = h5py.File('./legacy_data/Adience Face/faces_'+self.mode+'_dataset.h5', "r")
        self.images = self.dataset['data_'][()]
        self.targets = self.dataset['labels_'][()]
        self.labels = np.argmax(self.targets, axis=1)
        #

        # with h5py.File('./legacy_data/Adience Face/faces_'+self.mode+'_dataset.h5', "r") as original_file:
        #     images = original_file['data_'][()]
        #     targets = original_file['labels_'][()]
        #     labels = np.argmax(targets, axis=1)
        #     # 保留的数据索引
        #     indices_to_keep = np.where(labels != 5)[0]
        #     # 创建一个新的 HDF5 文件
        #     # 临时存储数据
        #     temp_data = {}
        #
        #     for key in original_file.keys():
        #         original_dataset = original_file[key]
        #         data_to_keep = np.array([original_dataset[i] for i in indices_to_keep])
        #         temp_data[key] = data_to_keep
        # original_file.close()
        # # 创建一个新的HDF5文件并写入数据
        # with h5py.File('new'+self.mode+'.h5', 'w') as new_file:
        #     for key, data in temp_data.items():
        #         new_file.create_dataset(key, data=data)
        # new_file.close()
        # self.dataset = h5py.File('new'+self.mode+'.h5', "r")
        # self.images = self.dataset['data_'][()]
        # self.targets = self.dataset['labels_'][()]
        # self.targets = np.hstack((self.targets[:, :5], self.targets[:, 6:]))
        # self.labels = np.argmax(self.targets, axis=1)

    def __getitem__(self, index: int):
        data, target = self.images[index], self.targets[index]
        img = Image.fromarray(data)
        img = self.transform(img)
        return {"image": img,
                "target": target.astype(float)}

    def __len__(self):
        return len(self.images)


class EyePACS(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]
        csv_file = os.path.join("./data/Ordinal_datasets/EyePACS/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)
        self.image = []
        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)
        # for i in range(len(self.image_list)):
        #     print(i)
        #     self.image.append(self.transform(self.read_image(self.image_list[i])))
        #     self.read_image(self.image_list[i]).close()
        # with open(f'{self.mode}_image.pkl', 'wb') as file:
        #     pickle.dump(self.image, file)

        # with open(f'./data/Ordinal_datasets/EyePACS/{self.mode}_image.pkl', 'rb') as file:
        #     self.image = pickle.load(file)
        # file.close()
    def __getitem__(self, index: int):
        #t0 = time.time()
        image_id, target = self.image_list[index], self.targets[index]
        #t1=time.time()
        #print(t1 - t0)
        image = self.read_image(image_id)
        #t2=time.time()
        #print(image)
        #print('readtime:', t2-t1)
        if self.transform is not None:
            image = self.transform(image)
            #print('transtime:', time.time()-t2)
            return {"image": image,
                    "target": target.astype(float)}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("./data/Ordinal_datasets/EyePACS/train_224/", image_id)
        image = Image.open(image_path)
        return image

    # def __getitem__(self, index: int):
    #     # image_id, target = self.image_list[index], self.targets[index]
    #     target = self.targets[index]
    #     # image = self.read_image(image_id)
    #     if self.transform is not None:
    #         # image = self.transform(image)
    #         # image = self.transform(self.image[index])
    #         return {"image": self.image[index],
    #                 "target": target}
    #
    # def __len__(self):
    #     return len(self.targets)
    #
    # def read_image(self, image_id):
    #     image_path = os.path.join("./data/Ordinal_datasets/EyePACS/train/", image_id)
    #     image = Image.open(image_path)
    #     return image

class APTOS(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]
        csv_file = os.path.join("./data/Ordinal_datasets/APTOS2019/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file)
        self.image = []
        self.image_list = self.file["Image Index"].values
        self.targets = self.file.iloc[0:, 1:].values.astype(np.float32)
        self.labels = np.argmax(self.targets, axis=1)
    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target.astype(float)}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id):
        image_path = os.path.join("./data/Ordinal_datasets/APTOS2019/train_224/", image_id+'.png')
        image = Image.open(image_path)
        return image

class IDRID(Dataset):
    def __init__(self, datapath, mode, transform=None):
        self.datapath = datapath
        self.mode = mode
        self.transform = transform

        assert self.mode in ["train", "valid", "test"]
        csv_file = os.path.join("./data/Ordinal_datasets/IDRiD/labels/", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file, lineterminator='\n')

        self.image_list = self.file["Image Index"].values

        self.targets = self.file.iloc[0:, 1:].values.astype(np.int).astype(np.float32)

        self.labels = np.argmax(self.targets, axis=1)
        if self.mode == "test":
            self.im_fold = "test"
        else:
            self.im_fold = "train"

    def __getitem__(self, index: int):
        image_id, target = self.image_list[index], self.targets[index]
        image = self.read_image(image_id, self.im_fold)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target}

    def __len__(self):
        return len(self.targets)

    def read_image(self, image_id, im_fold):
        image_path = os.path.join(f"./data/Ordinal_datasets/IDRiD/Images/{im_fold}_image", image_id + ".jpg")
        image = Image.open(image_path).convert("RGB")
        return image

class LIDC(Dataset):
    def __init__(self, mode, transform=None, seed=1041,
                 meta_csv="./data/LIDC-IDRI/data/Meta/meta_info.csv", metadata=None,
                 exclude_normal=False, data_root="./data/LIDC-IDRI"):
        # LIDC only: reuse the FedGIN reader-consensus rule; split membership is unchanged.
        from .lidc_labels import load_metadata, row_key
        self.mode = mode
        self.transform = transform
        assert self.mode in ["train", "valid", "test"]
        self.data_root = os.fspath(data_root)
        csv_file = os.path.join(self.data_root, "labels", self.mode + "_dataset.csv")
        self.file = pd.read_csv(csv_file, lineterminator='\n')
        if metadata is None:
            metadata = load_metadata(meta_csv, seed)
        keys = [row_key(row) for row in self.file.to_dict('records')]
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate patient/image rows in LIDC split: {csv_file}")
        missing = [key for key in keys if key not in metadata]
        if missing:
            raise ValueError(f"LIDC {mode}: {len(missing)} rows missing from master metadata; first: {missing[:3]}")
        references = [metadata[key] for key in keys]
        self.unfiltered_size = len(references)
        self.lidc_label_offset = int(bool(exclude_normal))
        self.num_classes = 5 if exclude_normal else 6
        self.source_indices = np.asarray([i for i, r in enumerate(references)
                                          if not exclude_normal or not r.clean], dtype=np.int64)
        if exclude_normal:
            references = [references[i] for i in self.source_indices]
            self.file = self.file.iloc[self.source_indices].reset_index(drop=True)
            if not references:
                raise ValueError(f'LIDC {mode}: no nodule samples remain after removing normal samples')
            logging.info('LIDC %s: excluded %d normal slices; remaining=%d; grades 1..5 -> internal 0..4',
                         mode, self.unfiltered_size - len(references), len(references))
        self.patient_id = self.file["patient_id"].values
        self.slice_id = np.asarray([r.image for r in references])
        self.list_of_malignancy = tuple(r.ratings for r in references)
        self.lidc_reader_ratings = tuple(tuple(v - self.lidc_label_offset for v in r.ratings)
                                         for r in references)
        self.sample_ids = tuple(f"{r.patient}/{r.image}" for r in references)
        self.benign_flag = np.asarray([r.clean for r in references], dtype=bool)
        self.real_labels = np.asarray([r.majority - self.lidc_label_offset for r in references], dtype=np.int64)
        self.real_labels.setflags(write=False)
        # Evaluation references only; local losses still read targets/labels below.
        self.lidc_reference_labels = {
            'majority': self.real_labels,
            'median': np.asarray([r.median - self.lidc_label_offset for r in references], dtype=np.int64),
        }
        self.lidc_reader_counts = np.asarray([len(r.ratings) for r in references], dtype=np.int64)
        self.lidc_reference_probabilities = np.zeros((len(references), self.num_classes), dtype=np.float64)
        for i, reference in enumerate(references):
            if reference.clean:
                self.lidc_reference_probabilities[i, 0] = 1.0
            else:
                self.lidc_reference_probabilities[i] = np.bincount(
                    self.lidc_reader_ratings[i], minlength=self.num_classes) / len(reference.ratings)
        self.targets = np.eye(self.num_classes, dtype=np.float32)[self.real_labels]
        self.labels = self.real_labels.copy()
        logging.info("LIDC %s: %d master-matched slices, %d clean; reader-vote reference, seed=%d",
                     mode, len(self.labels), int(self.benign_flag.sum()), seed)

    def __getitem__(self, index: int):
        patient_id, slice_id, target = f"LIDC-IDRI-{int(self.patient_id[index]):04d}", f"{self.slice_id[index]}.npy", self.targets[index]
        if self.benign_flag[index] == 0:
            path_image = os.path.join(self.data_root, "data", "Image", patient_id, slice_id)
        else:
            path_image = os.path.join(self.data_root, "data", "Clean", "Image", patient_id, slice_id)
        image = self.read_image(path_image)
        if self.transform is not None:
            image = self.transform(image)
            return {"image": image,
                    "target": target}

    def __len__(self):
        return len(self.targets)

    def read_image(self, path_image):
        im_grey = np.load(path_image, allow_pickle=False)
        # LIDC only: reject malformed slices instead of silently corrupting intensities.
        if im_grey.ndim != 2 or not im_grey.size or im_grey.dtype.kind not in "buif":
            raise ValueError(f"LIDC image must be a nonempty real 2D array: {path_image}; "
                             f"shape={im_grey.shape}, dtype={im_grey.dtype}")
        if not np.isfinite(im_grey).all():
            raise ValueError(f"LIDC image contains NaN/Inf: {path_image}")
        low, high = float(im_grey.min()), float(im_grey.max())
        if low < 0.0 or high > 1.0:
            # Preserve intensity order for out-of-range preprocessed floats; do not assume HU.
            im_grey = im_grey.astype(np.float64, copy=False)
            im_grey = ((im_grey - low) / (high - low)
                       if high > low else np.zeros_like(im_grey))
        # Already-normalized slices keep their previous mapping; guard round-off before uint8.
        img_pil = Image.fromarray((np.clip(im_grey, 0.0, 1.0) * 255).astype(np.uint8))
        image = img_pil.convert("RGB")
        return image
