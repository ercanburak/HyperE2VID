"""
Adapted from https://github.com/TimoStoff/event_cnn_minimal/blob/master/trainer/trainer.py
"""
import time
from math import inf

import torch

from parse_config import ConfigParser
from utils.loss import PerceptualLoss, temporal_consistency_loss


def mean(values):
    return sum(values) / len(values)


class Trainer:
    """
    Trains the network on sequences, with losses calculated every `loss_period` time steps and truncated
    backpropagation through time. Validates every `valid_period` epochs and saves the model with the best
    validation loss.
    """

    def __init__(self, model, optimizer, config, data_loader, valid_data_loader, device, run_dir, logger):
        self.model = model.to(device)
        self.optimizer = optimizer
        self.config = config
        self.data_loader = data_loader
        self.valid_data_loader = valid_data_loader
        self.device = device
        self.run_dir = run_dir
        self.logger = logger

        cfg_trainer = config['trainer']
        self.epochs = cfg_trainer['epochs']
        self.early_stop = cfg_trainer['early_stop']
        self.warmup_epochs = cfg_trainer['warmup_epochs']
        self.loss_period = cfg_trainer['loss_period']
        self.tbptt_period = cfg_trainer['tbptt_period']
        self.valid_period = cfg_trainer['valid_period']
        assert 0 < self.tbptt_period < self.loss_period, \
            'Truncated backpropagation through time period must be positive and smaller than loss period'

        self.perceptual_loss = PerceptualLoss(device)
        self.log_step = max(len(data_loader) // 100, 1)
        self.val_log_step = max(len(valid_data_loader) // 100, 1)

    def forward_sequence(self, sequence, epoch=None):
        """
        Run the network on a sequence and calculate the losses.

        :param sequence: list of batched items, each with the keys 'events', 'frame' and 'flow'
        :param epoch: current training epoch, or None for validation
        :return: dict with the perceptual loss, the temporal consistency loss and their sum
        """
        seq_len = len(sequence)

        # Loss will be calculated every loss_period time steps
        loss_calculation_steps = {i for i in range(seq_len) if (seq_len - i - 1) % self.loss_period == 0}

        # States will be detached for the time steps that are not in the truncation periods before the losses
        bptt_steps = set()
        for loss_calc_step in loss_calculation_steps:
            bptt_steps.update(range(loss_calc_step - self.tbptt_period, loss_calc_step))

        self.model.reset_states()

        losses = {'perceptual_loss': [], 'temporal_consistency_loss': []}
        prev_gt = None
        prev_pred = None
        for i, item in enumerate(sequence):
            events = item['events'].float().to(self.device)
            gt_img = item['frame'].float().to(self.device)
            flow = item['flow'].float().to(self.device)

            pred = self.model(events)['image']

            if epoch is not None:
                # Curriculum learning: the previous image for context fusion gradually changes from the ground
                # truth image to the image that the network reconstructs. Epochs are counted from 1.
                beta = min(1, epoch / (self.warmup_epochs + 1))
                self.model.prev_recs = beta * pred.detach() + (1 - beta) * gt_img

            if i in loss_calculation_steps:
                losses['perceptual_loss'].append(self.perceptual_loss(pred, gt_img))
                if i >= 2:  # not calculated for the first two time steps of a sequence
                    # the flow is from the previous image to the current one, and the loss needs the reverse
                    losses['temporal_consistency_loss'].append(
                        temporal_consistency_loss(prev_gt, gt_img, prev_pred, pred, -flow))

            if i not in bptt_steps:
                self.model.detach_states()

            prev_gt = gt_img
            prev_pred = pred

        losses = {k: mean(v) for k, v in losses.items() if v}
        losses['loss'] = sum(losses.values())
        return losses

    def train_epoch(self, epoch):
        self.model.train()
        totals = {}
        for batch_idx, sequence in enumerate(self.data_loader):
            self.optimizer.zero_grad()
            losses = self.forward_sequence(sequence, epoch)
            losses['loss'].backward()
            self.optimizer.step()
            self.update_totals(totals, losses)
            if batch_idx % self.log_step == 0:
                self.log_progress('Train', epoch, batch_idx, len(self.data_loader), losses)
        return {k: v / len(self.data_loader) for k, v in totals.items()}

    def valid_epoch(self, epoch):
        self.model.eval()
        totals = {}
        with torch.no_grad():
            for batch_idx, sequence in enumerate(self.valid_data_loader):
                losses = self.forward_sequence(sequence)
                self.update_totals(totals, losses)
                if batch_idx % self.val_log_step == 0:
                    self.log_progress('Valid', epoch, batch_idx, len(self.valid_data_loader), losses)
        return {'val_' + k: v / len(self.valid_data_loader) for k, v in totals.items()}

    def train(self):
        best_val_loss = inf
        not_improved_count = 0
        for epoch in range(1, self.epochs + 1):
            epoch_start_time = time.time()
            log = self.train_epoch(epoch)
            if epoch % self.valid_period == 0:
                log.update(self.valid_epoch(epoch))
            log['epoch_time_sec'] = int(time.time() - epoch_start_time)

            self.logger.info('Epoch {}: '.format(epoch) + ', '.join('{}: {}'.format(k, v) for k, v in log.items()))

            if 'val_loss' in log and log['val_loss'] <= best_val_loss:
                best_val_loss = log['val_loss']
                not_improved_count = 0
                self.save_checkpoint()
                self.logger.info('Validation loss improved in epoch {}. Saved the model.'.format(epoch))
            else:
                not_improved_count += 1

            if not_improved_count > self.early_stop:
                self.logger.info('Validation loss did not improve for the last {} epochs. '
                                 'Training stops.'.format(self.early_stop))
                break

    def save_checkpoint(self):
        """
        Save the model in the format of the pretrained HyperE2VID model, which EVREAL can load.
        """
        state = {
            'arch': type(self.model).__name__,
            'state_dict': self.model.state_dict(),
            'config': ConfigParser({'arch': self.config['arch']})
        }
        torch.save(state, str(self.run_dir / 'model.pth'))

    @staticmethod
    def update_totals(totals, losses):
        for k, v in losses.items():
            totals[k] = totals.get(k, 0.0) + v.item()

    def log_progress(self, mode, epoch, batch_idx, num_batches, losses):
        msg = '{} Epoch: {} [{}/{} ({:.0f}%)]'.format(mode, epoch, batch_idx, num_batches,
                                                     100.0 * batch_idx / num_batches)
        for k, v in losses.items():
            msg += ' {}: {:.4f}'.format(k, v.item())
        self.logger.debug(msg)
