"""
Reconstructs intensity images from the events of a sequence, with a HyperE2VID model.
"""
import argparse
import bisect
import json
import os

import numpy as np
import torch
import torch.nn.functional as F
from torchvision.io import write_png

import model.model as model_arch
import parse_config  # noqa: F401 (needed to unpickle the config object that is stored in the checkpoint)
from utils.event_utils import events_to_voxel_torch


class MemMapEvents:
    """
    Events of a sequence saved as NumPy memory-mapped files in a folder, which is the format of the training data
    and of EVREAL.
    """
    time_scale = 1.0  # the timestamps are in seconds

    def __init__(self, path):
        self.t = np.load(os.path.join(path, 'events_ts.npy'), mmap_mode='r').squeeze()
        self.xy = np.load(os.path.join(path, 'events_xy.npy'), mmap_mode='r').squeeze()
        self.p = np.load(os.path.join(path, 'events_p.npy'), mmap_mode='r').squeeze()

        self.sensor_size = None
        metadata_path = os.path.join(path, 'metadata.json')
        if os.path.exists(metadata_path):
            with open(metadata_path) as f:
                self.sensor_size = tuple(json.load(f)['sensor_resolution'][:2])

        self.frame_ts = None
        frame_ts_path = os.path.join(path, 'images_ts.npy')
        frame_event_indices_path = os.path.join(path, 'image_event_indices.npy')
        if os.path.exists(frame_ts_path) and os.path.exists(frame_event_indices_path):
            self.frame_ts = np.load(frame_ts_path).reshape(-1)
            self.frame_event_indices = np.load(frame_event_indices_path).reshape(-1)

    def get_events(self, idx0, idx1):
        xy = self.xy[idx0:idx1]
        return xy[:, 0], xy[:, 1], self.t[idx0:idx1], self.p[idx0:idx1]


class H5Events:
    """
    Events of a sequence in an HDF5 file that has one dataset for each of the x, y, t and p values of the events.
    """
    layouts = (('events/x', 'events/y', 'events/t', 'events/p'),  # DSEC
               ('x', 'y', 't', 'p'),  # e2calib, EDS
               ('events/xs', 'events/ys', 'events/ts', 'events/ps'))  # event_cnn_minimal (ECD and HQF as HDF5)

    def __init__(self, path):
        import h5py
        try:
            import hdf5plugin  # noqa: F401 (registers the Blosc filter, which is used in the files of DSEC)
        except ImportError:
            pass

        self.file = h5py.File(path, 'r')
        for layout in self.layouts:
            if all(name in self.file for name in layout):
                self.x, self.y, self.t, self.p = (self.file[name] for name in layout)
                break
        else:
            raise ValueError('%s has none of these event layouts: %s' % (path, ', '.join(map(str, self.layouts))))
        try:
            self.t[0]
        except OSError as error:
            raise OSError('Cannot read the events in %s. If the file is compressed with Blosc, as the files of DSEC '
                          'are, please install hdf5plugin.' % path) from error
        # integer timestamps are in microseconds, and floating-point timestamps are in seconds
        self.time_scale = 1e-6 if np.issubdtype(self.t.dtype, np.integer) else 1.0

        self.sensor_size = None
        if 'sensor_resolution' in self.file.attrs:
            self.sensor_size = tuple(int(size) for size in self.file.attrs['sensor_resolution'][:2])

        self.frame_ts = None
        if 'images' in self.file:
            images = [self.file['images'][name] for name in sorted(self.file['images'])]
            self.frame_ts = np.array([image.attrs['timestamp'] for image in images])
            # the event index of each frame is searched for if the file does not have it
            self.frame_event_indices = [image.attrs['event_idx'] if 'event_idx' in image.attrs
                                        else bisect.bisect_left(self.t, ts) for image, ts in zip(images, self.frame_ts)]

    def get_events(self, idx0, idx1):
        return self.x[idx0:idx1], self.y[idx0:idx1], self.t[idx0:idx1], self.p[idx0:idx1]


def get_event_windows(events, window_duration=None, num_events=None):
    """
    Yields, for each reconstruction, the index of the first event of its event window, the index after the last
    event, and the timestamp of the reconstruction in seconds.
    """
    if num_events is not None:
        for idx0 in range(0, len(events.t) - num_events + 1, num_events):
            idx1 = idx0 + num_events
            yield idx0, idx1, events.t[idx1 - 1] * events.time_scale
    elif window_duration is not None:
        t0, tk = events.t[0], events.t[-1]
        duration = window_duration / events.time_scale
        idx0 = 0
        for i in range(int((tk - t0) / duration)):
            t_end = t0 + (i + 1) * duration
            idx1 = bisect.bisect_left(events.t, t_end, idx0)
            yield idx0, idx1, t_end * events.time_scale
            idx0 = idx1
    else:
        # the events between the previous frame and each frame, as in the training and in EVREAL
        for i in range(len(events.frame_ts) - 1):
            idx0 = events.frame_event_indices[max(i - 1, 0)]
            idx1 = events.frame_event_indices[i]
            yield idx0, idx1, events.frame_ts[i] * events.time_scale


def get_voxel_grid(events, idx0, idx1, num_bins, sensor_size):
    if idx1 <= idx0:
        return torch.zeros((num_bins, *sensor_size), dtype=torch.float32)
    xs, ys, ts, ps = events.get_events(idx0, idx1)
    xs = torch.from_numpy(xs.astype(np.float32))
    ys = torch.from_numpy(ys.astype(np.float32))
    ts = torch.from_numpy(((ts - ts[0]) * events.time_scale).astype(np.float32))
    ps = torch.from_numpy(np.where(ps > 0, 1.0, -1.0).astype(np.float32))
    return events_to_voxel_torch(xs, ys, ts, ps, num_bins, sensor_size=sensor_size)


def main():
    parser = argparse.ArgumentParser(description='Reconstruct intensity images from events with HyperE2VID')
    parser.add_argument('-c', '--checkpoint', required=True, type=str, help='path to the model file')
    parser.add_argument('-i', '--input', required=True, type=str,
                        help='events of a sequence: a folder of NumPy memmap files, or an HDF5 file')
    parser.add_argument('-o', '--output_folder', required=True, type=str,
                        help='folder to write the reconstructed images to')
    window = parser.add_mutually_exclusive_group()
    window.add_argument('-T', '--window_duration', default=None, type=float,
                        help='duration of each event window, in milliseconds (default: the events between two '
                             'frames if the input has frame timestamps, 33.33 otherwise)')
    window.add_argument('-N', '--num_events', default=None, type=int,
                        help='number of events in each event window')
    parser.add_argument('--height', default=None, type=int, help='sensor height, if the input does not have it')
    parser.add_argument('--width', default=None, type=int, help='sensor width, if the input does not have it')
    args = parser.parse_args()

    events = MemMapEvents(args.input) if os.path.isdir(args.input) else H5Events(args.input)
    if args.height is not None and args.width is not None:
        sensor_size = (args.height, args.width)
    elif events.sensor_size is not None:
        sensor_size = events.sensor_size
    else:
        parser.error('the input does not have the sensor size, please give --height and --width')
    height, width = sensor_size

    window_duration = args.window_duration
    if window_duration is None and args.num_events is None and events.frame_ts is None:
        window_duration = 33.33
    if window_duration is not None:
        window_duration /= 1000

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = torch.load(args.checkpoint, map_location=device, weights_only=False)
    model = checkpoint['config'].init_obj('arch', model_arch)
    model.load_state_dict(checkpoint['state_dict'])
    model = model.to(device)
    model.eval()

    # the height and the width of the network input must be divisible by 2^num_encoders
    factor = 2 ** model.num_encoders
    pad_h, pad_w = -height % factor, -width % factor
    top, left = pad_h - pad_h // 2, pad_w - pad_w // 2
    padding = (left, pad_w - left, top, pad_h - top)

    os.makedirs(args.output_folder, exist_ok=True)
    num_images = 0
    model.reset_states()
    with torch.no_grad(), open(os.path.join(args.output_folder, 'timestamps.txt'), 'w') as timestamps_file:
        for idx0, idx1, timestamp in get_event_windows(events, window_duration, args.num_events):
            voxel = get_voxel_grid(events, idx0, idx1, model.num_bins, sensor_size)
            voxel = F.pad(voxel.unsqueeze(0).to(device), padding)
            image = model(voxel)['image'][0, :, top:top + height, left:left + width]
            image = (image.clamp(0, 1) * 255).round().to(torch.uint8)
            write_png(image.cpu(), os.path.join(args.output_folder, 'frame_{:010d}.png'.format(num_images)))
            timestamps_file.write('{} {:.15f}\n'.format(num_images, timestamp))
            num_images += 1
    print('Wrote {} images to {}'.format(num_images, args.output_folder))


if __name__ == '__main__':
    main()
