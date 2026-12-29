import random

import torch

"""
    Data augmentation functions that operate directly on tensors, and that can transform an optic flow field as well.
    Adapted from https://github.com/TimoStoff/event_cnn_minimal/blob/master/utils/data_augmentation.py
"""


def add_hot_pixels_to_sequence_(sequence, hot_pixel_std=1.0, max_hot_pixel_fraction=0.001):
    """
    Add the same random offsets to a random set of pixels in the event tensors of all items of a sequence.
    """
    hot_pixel_fraction = random.uniform(0, max_hot_pixel_fraction)
    voxel = sequence[0]['events']
    num_hot_pixels = int(hot_pixel_fraction * voxel.shape[-1] * voxel.shape[-2])
    x = torch.randint(0, voxel.shape[-1], (num_hot_pixels,))
    y = torch.randint(0, voxel.shape[-2], (num_hot_pixels,))
    val = torch.randn(num_hot_pixels, dtype=voxel.dtype, device=voxel.device)
    val *= hot_pixel_std
    for item in sequence:
        for i in range(num_hot_pixels):
            item['events'][..., :, y[i], x[i]] += val[i]


def add_noise_to_voxel(voxel, noise_std=1.0, noise_fraction=0.1):
    """
    Add zero-mean Gaussian noise to a fraction of the elements of an event tensor.
    """
    noise = noise_std * torch.randn_like(voxel)  # mean = 0, std = noise_std
    if noise_fraction < 1.0:
        mask = torch.rand_like(voxel) >= noise_fraction
        noise.masked_fill_(mask, 0)
    return voxel + noise


class Compose(object):
    """
    Compose several transforms together.
    """

    def __init__(self, transforms):
        self.transforms = transforms

    def __call__(self, x, is_flow=False):
        for t in self.transforms:
            x = t(x, is_flow)
        return x


class RandomCrop(object):
    """
    Crop the tensor at a random location.
    """

    def __init__(self, size):
        self.size = (size, size)

    @staticmethod
    def get_params(x, output_size):
        w, h = x.shape[2], x.shape[1]
        th, tw = output_size
        if th > h or tw > w:
            raise Exception("Input size {}x{} is less than desired cropped size {}x{}".format(w, h, tw, th))
        if w == tw and h == th:
            return 0, 0, h, w

        i = random.randint(0, h - th)
        j = random.randint(0, w - tw)

        return i, j, th, tw

    def __call__(self, x, is_flow=False):
        """
        :param x: [C x H x W] Tensor to be cropped.
        :param is_flow: this parameter does not have any effect
        :return Tensor: Cropped tensor.
        """
        i, j, h, w = self.get_params(x, self.size)
        return x[:, i:i + h, j:j + w]


class RandomFlip(object):
    """
    Flip tensor along last two dims.
    """

    def __init__(self, p_hflip=0.5, p_vflip=0.5):
        self.p_hflip = p_hflip
        self.p_vflip = p_vflip

    def __call__(self, x, is_flow=False):
        """
        :param x: [... x H x W] Tensor to be flipped.
        :param is_flow: if True, x is an [... x 2 x H x W] displacement field, which will also be transformed
        :return Tensor: Flipped tensor.
        """
        assert len(x.shape) >= 2
        if is_flow:
            assert len(x.shape) >= 3
            assert x.shape[-3] == 2

        dims = []
        if random.random() < self.p_hflip:
            dims.append(-1)

        if random.random() < self.p_vflip:
            dims.append(-2)

        if not dims:
            return x

        flipped = torch.flip(x, dims=dims)
        if is_flow:
            for d in dims:
                idx = -(d + 1)  # swap since flow is x, y
                flipped[..., idx, :, :] *= -1
        return flipped
