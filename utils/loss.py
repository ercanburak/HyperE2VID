"""
Adapted from https://github.com/TimoStoff/event_cnn_minimal/blob/master/utils/loss.py
"""
import os

import lpips
import torch
import torch.nn.functional as F


class PerceptualLoss:
    """
    Learned perceptual image patch similarity (LPIPS) between predicted and ground truth images.
    """

    def __init__(self, device, net='alex'):
        # The weights of the linear layers are loaded here and not by the lpips package (pretrained=False), since
        # the package loads them with the defaults of torch.load, which fails for this file in recent PyTorch.
        self.model = lpips.LPIPS(net=net, pretrained=False, verbose=False)
        weights_path = os.path.join(os.path.dirname(lpips.__file__), 'weights', 'v0.1', net + '.pth')
        self.model.load_state_dict(torch.load(weights_path, map_location='cpu', weights_only=False), strict=False)
        self.model.requires_grad_(False)
        self.model.to(device)

    def __call__(self, pred, target):
        """
        :param pred: [N x 1 x H x W] predicted image with values in [0, 1]
        :param target: [N x 1 x H x W] ground truth image with values in [0, 1]
        """
        pred = torch.cat([pred, pred, pred], dim=1)
        target = torch.cat([target, target, target], dim=1)
        dist = self.model.forward(pred, target, normalize=True)  # normalize scales images from [0, 1] to [-1, 1]
        return dist.mean()


def temporal_consistency_loss(image0, image1, processed0, processed1, flow01, alpha=50.0):
    """
    Temporal loss, as described in Eq. (2) of the paper 'Learning Blind Video Temporal Consistency',
    Lai et al., ECCV'18.

    The temporal loss is the warping error between two processed frames (image reconstructions),
    after the images have been aligned using the flow `flow01`.
    The input (ground truth) images `image0` and `image1` are used to estimate a visibility mask.

    :param image0: [N x C x H x W] input image 0
    :param image1: [N x C x H x W] input image 1
    :param processed0: [N x C x H x W] processed image (reconstruction) 0
    :param processed1: [N x C x H x W] processed image (reconstruction) 1
    :param flow01: [N x 2 x H x W] displacement map from image1 to image0
    :param alpha: used for computation of the visibility mask (default: 50.0)
    """
    t_width, t_height = image0.shape[3], image0.shape[2]
    xx, yy = torch.meshgrid(torch.arange(t_width), torch.arange(t_height), indexing='ij')  # xx, yy -> WxH
    xx = xx.to(image0.device)
    yy = yy.to(image0.device)
    xx.transpose_(0, 1)
    yy.transpose_(0, 1)
    xx, yy = xx.float(), yy.float()

    flow01_x = flow01[:, 0, :, :]  # N x H x W
    flow01_y = flow01[:, 1, :, :]  # N x H x W

    warping_grid_x = xx + flow01_x  # N x H x W
    warping_grid_y = yy + flow01_y  # N x H x W

    # normalize warping grid to [-1,1]
    warping_grid_x = (2 * warping_grid_x / (t_width - 1)) - 1
    warping_grid_y = (2 * warping_grid_y / (t_height - 1)) - 1

    warping_grid = torch.stack([warping_grid_x, warping_grid_y], dim=3)  # N x H x W x 2

    image0_warped_to1 = F.grid_sample(image0, warping_grid, align_corners=False)
    visibility_mask = torch.exp(-alpha * (image1 - image0_warped_to1) ** 2)
    processed0_warped_to1 = F.grid_sample(processed0, warping_grid, align_corners=False)

    tc_map = visibility_mask * torch.abs(processed1 - processed0_warped_to1)

    return tc_map.mean()
