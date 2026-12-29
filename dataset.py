"""
Adapted from https://github.com/TimoStoff/event_cnn_minimal/blob/master/data_loader/dataset.py
"""
import os
import random

import numpy as np
import torch
from torch.utils.data import ConcatDataset, DataLoader, Dataset

from utils.data_augmentation import Compose, RandomCrop, RandomFlip, add_hot_pixels_to_sequence_, add_noise_to_voxel
from utils.event_utils import events_to_voxel_torch


class MemMapDataset(Dataset):
    """
    Dataset for a sequence of events, frames and optic flow maps, saved as NumPy memory-mapped files.
    For each index, returns a dict containing:
        * frame is a 1 x H x W tensor containing the frame at that index
        * events is a C x H x W tensor containing the voxel grid of the events between the previous frame
          and the frame at that index
        * flow is a 2 x H x W tensor containing the optic flow (displacement) at that index

    Parameters:
        data_path Path to the folder containing the memory-mapped files of the sequence
        num_bins The number of bins desired in the voxel grid
        crop_size If given, the size of the random crops
        random_flip If True, items are flipped randomly, horizontally and vertically
    """

    def __init__(self, data_path, num_bins=5, crop_size=None, random_flip=False):
        assert os.path.isdir(data_path), '%s is not a valid data_path' % data_path
        self.num_bins = num_bins

        self.events_t = np.load(os.path.join(data_path, 'events_ts.npy'), mmap_mode='r').squeeze()
        self.events_xy = np.load(os.path.join(data_path, 'events_xy.npy'), mmap_mode='r').squeeze()
        self.events_p = np.load(os.path.join(data_path, 'events_p.npy'), mmap_mode='r').squeeze()
        self.images = np.load(os.path.join(data_path, 'images.npy'), mmap_mode='r')
        self.image_event_indices = np.load(os.path.join(data_path, 'image_event_indices.npy'))
        self.optic_flow = np.load(os.path.join(data_path, 'flow.npy'), mmap_mode='r')
        assert len(self.events_p) == len(self.events_xy) and len(self.events_p) == len(self.events_t), \
            "Number of events, timestamps and coordinates do not match"

        self.sensor_resolution = self.images[0].shape[:2]
        self.length = len(self.images) - 1

        transforms = []
        if crop_size is not None:
            transforms.append(RandomCrop(crop_size))
        if random_flip:
            transforms.append(RandomFlip())
        self.transform = Compose(transforms) if transforms else None

    def __len__(self):
        return self.length

    def __getitem__(self, index, seed=None):
        """
        Get data at index.
            :param index: index of data
            :param seed: random seed for data augmentation
        """
        assert 0 <= index < self.__len__(), "index {} out of bounds (0 <= x < {})".format(index, self.__len__())
        seed = random.randint(0, 2 ** 32) if seed is None else seed

        # events between the previous frame and this frame
        idx0 = self.image_event_indices[max(index - 1, 0)][0]
        idx1 = self.image_event_indices[index][0]
        xy = self.events_xy[idx0:idx1]
        xs = xy[:, 0].astype(np.float32)
        ys = xy[:, 1].astype(np.float32)
        ts = self.events_t[idx0:idx1]
        ps = self.events_p[idx0:idx1] * 2.0 - 1.0

        dt = ts[-1] - ts[0] if len(ts) > 0 else 0.0
        if len(xs) < 3:
            voxel = torch.zeros((self.num_bins, *self.sensor_resolution), dtype=torch.float32)
        else:
            xs = torch.from_numpy(xs)
            ys = torch.from_numpy(ys)
            ts = torch.from_numpy((ts - ts[0]).astype(np.float32))
            ps = torch.from_numpy(ps.astype(np.float32))
            voxel = events_to_voxel_torch(xs, ys, ts, ps, self.num_bins, sensor_size=self.sensor_resolution)
        voxel = self.apply_transform(voxel, seed).float()

        frame = torch.from_numpy(np.array(self.images[index][:, :, 0])).float().unsqueeze(0) / 255
        frame = self.apply_transform(frame, seed)

        # convert flow to displacement (pix)
        flow = torch.from_numpy(self.optic_flow[index] * np.float32(dt))
        flow = self.apply_transform(flow, seed, is_flow=True)

        return {'frame': frame, 'flow': flow, 'events': voxel}

    def apply_transform(self, x, seed, is_flow=False):
        """
        Augment a tensor. The seed makes sure that the events, frame and flow of an item (and all the items of a
        sequence) are transformed in the same way.
        """
        if self.transform:
            random.seed(seed)
            x = self.transform(x, is_flow)
        return x


class SequenceDataset(Dataset):
    """
    Load sequences of time-synchronized {event tensors + frames + flows} from a folder.
    """

    def __init__(self, data_root, sequence_length, proba_pause_when_running=0.0, proba_pause_when_paused=0.0,
                 noise_kwargs=None, hot_pixel_kwargs=None, dataset_kwargs=None):
        self.L = sequence_length
        self.proba_pause_when_running = proba_pause_when_running
        self.proba_pause_when_paused = proba_pause_when_paused
        self.noise_kwargs = noise_kwargs
        self.hot_pixel_kwargs = hot_pixel_kwargs
        assert self.L > 0

        self.dataset = MemMapDataset(data_root, **(dataset_kwargs or {}))
        if self.L >= len(self.dataset):
            self.length = 0
        else:
            self.length = (len(self.dataset) - self.L) // self.L + 1

    def __len__(self):
        return self.length

    def __getitem__(self, i):
        """
        Returns a list containing synchronized events <-> frame pairs
            [e_{i-L} <-> I_{i-L},
             e_{i-L+1} <-> I_{i-L+1},
            ...,
            e_{i-1} <-> I_{i-1},
            e_i <-> I_i]
        """
        assert 0 <= i < self.length

        # generate a random seed here, that we will pass to the transform function
        # of each item, to make sure all the items in the sequence are transformed
        # in the same way
        seed = random.randint(0, 2 ** 32)

        # data augmentation: add random, virtual "pauses",
        # i.e. zero out random event tensors and repeat the last frame
        sequence = []

        # add the first element (i.e. do not start with a pause)
        k = 0
        j = i * self.L
        item = self.dataset.__getitem__(j, seed)
        sequence.append(item)

        paused = False
        for n in range(self.L - 1):

            # decide whether we should make a "pause" at this step
            # the probability of "pause" is conditioned on the previous state (to encourage long sequences)
            u = np.random.rand()
            if paused:
                probability_pause = self.proba_pause_when_paused
            else:
                probability_pause = self.proba_pause_when_running
            paused = (u < probability_pause)

            if paused:
                # add a tensor filled with zeros, paired with the last frame
                # do not increase the counter
                item = self.dataset.__getitem__(j + k, seed)
                item['events'].fill_(0.0)
                item['flow'].fill_(0.0)
            else:
                # normal case: append the next item to the list
                k += 1
                item = self.dataset.__getitem__(j + k, seed)

            sequence.append(item)
            # add noise
            if self.noise_kwargs:
                item['events'] = add_noise_to_voxel(item['events'], **self.noise_kwargs)

        # add hot pixels
        if self.hot_pixel_kwargs:
            add_hot_pixels_to_sequence_(sequence, **self.hot_pixel_kwargs)

        return sequence


class SequenceDataLoader(DataLoader):
    """
    Data loader for the sequences of all the folders listed in a text file (one folder per line).
    """

    def __init__(self, data_file, batch_size, shuffle, num_workers, **sequence_kwargs):
        with open(data_file) as f:
            data_paths = [line.strip() for line in f if line.strip()]
        dataset = ConcatDataset([SequenceDataset(data_path, **sequence_kwargs) for data_path in data_paths])
        super().__init__(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                         pin_memory=True, drop_last=True)
