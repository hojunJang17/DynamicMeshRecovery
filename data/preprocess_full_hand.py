"""Sample full hand point cloud sequences from InterHand2.6M and HanCo (5 fps).

Usage (from the repository root):
    python data/preprocess_full_hand.py interhand --interhand_dir raw_data/InterHand2.6M/annotations
    python data/preprocess_full_hand.py hanco --hanco_dir raw_data/HanCo --contra_hand_dir raw_data/contra-hand

InterHand2.6M uses the released MANO fits (InterHand2.6M_<split>_MANO_NeuralAnnot.json).
HanCo uses the MANO parameters predicted from camera 0 by the network of the HanCo authors
(https://github.com/lmb-freiburg/contra-hand), which has to be cloned separately.
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import trimesh
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'src', 'dataset'))
from manopth.manolayer import ManoLayer

NUM_FRAMES = 40
NUM_POINTS = 2500


def to_world(x):
    """MANO frame to the frame used by the network."""
    return np.stack([x[..., 2], x[..., 1], -x[..., 0]], axis=-1)


def mirror_pose(pose):
    """Convert a left hand pose (axis-angle) to the equivalent right hand pose."""
    pose = pose.reshape(-1, 3).copy()
    pose[:, 1:] *= -1
    return pose.reshape(-1)


def save_sequence(path, mano, pose, shape, trans):
    """pose (T, 48), shape (10,) or (T, 10), trans (T, 3) in meters. Outputs are scaled by 10."""
    pose = torch.as_tensor(np.asarray(pose), dtype=torch.float32)
    trans = torch.as_tensor(np.asarray(trans), dtype=torch.float32)
    shape = torch.as_tensor(np.asarray(shape), dtype=torch.float32)
    if shape.dim() == 1:
        shape = shape[None].repeat(len(pose), 1)
    with torch.no_grad():
        vertices, joints = mano(pose, shape, trans)
    vertices, joints = vertices.numpy() * 10, joints.numpy() * 10
    faces = mano.th_faces.numpy()
    points = np.stack([trimesh.sample.sample_surface(trimesh.Trimesh(v, faces, process=False), NUM_POINTS)[0]
                       for v in vertices])
    np.savez_compressed(path,
                        points=to_world(points).astype(np.float32),
                        joints=to_world(joints).astype(np.float32),
                        body_pose=pose.numpy(),
                        body_shape=shape.numpy(),
                        trans=trans.numpy() * 10)


def consecutive_chunks(frames, step):
    """Split frame ids into runs with a constant step, then into chunks of NUM_FRAMES or longer."""
    chunks = []
    for run in np.split(frames, np.where(np.diff(frames) != step)[0] + 1):
        if len(run) < NUM_FRAMES:
            continue
        starts = np.arange(len(run) // NUM_FRAMES) * NUM_FRAMES
        ends = np.append(starts[1:], len(run))
        chunks += [run[s:e] for s, e in zip(starts, ends)]
    return chunks


def process_interhand(args, mano):
    # Frame ids are 30 fps for test/val and 90 fps for train, so these steps give 5 fps.
    for split, step in (('train', 18), ('val', 6), ('test', 6)):
        path = os.path.join(args.interhand_dir, split, 'InterHand2.6M_%s_MANO_NeuralAnnot.json' % split)
        if not os.path.exists(path):
            print('%s does not exist, skipped' % path)
            continue
        with open(path) as f:
            data = json.load(f)
        for capture, frames in data.items():
            if split == 'val':
                save_dir = os.path.join(args.out_dir, 'train', 'InterHand', capture + '_v')
            else:
                save_dir = os.path.join(args.out_dir, split, 'InterHand', capture)
            os.makedirs(save_dir, exist_ok=True)
            for side in ('right', 'left'):
                # Keep the order of the annotation file: it reproduces the sequences used in the paper.
                valid = np.array([int(k) for k in frames if frames[k][side] is not None], dtype=int)
                for idx, chunk in enumerate(tqdm(consecutive_chunks(valid, step),
                                                 desc='%s/%s/%s' % (split, capture, side))):
                    info = [frames[str(k)][side] for k in chunk]
                    pose = np.array([x['pose'] for x in info])
                    if side == 'left':
                        pose = np.stack([mirror_pose(p) for p in pose])
                    save_sequence(os.path.join(save_dir, '%s_%s_%d.npz' % (capture, side[0], idx)),
                                  mano, pose, np.array(info[0]['shape']), np.array([x['trans'] for x in info]))


def load_hanco_network(contra_hand_dir):
    """Load the MANO regressor of contra-hand without shadowing the modules of this repository."""
    sys.path.insert(0, os.path.abspath(contra_hand_dir))
    from nets.ResNet import resnet50
    from utils.mano_utils import apply_scaling, pred_to_mano
    model = resnet50(pretrained=False, head_type='mano')
    state = torch.load(os.path.join(contra_hand_dir, 'ckpt', 'model_mano.pth'), map_location='cpu')
    state = {k[len('model.'):]: v for k, v in state.items() if k.startswith('model.')}
    missing, _ = model.load_state_dict(state, strict=False)     # the checkpoint has an extra, unused head
    assert not missing, missing
    return model.eval(), apply_scaling, pred_to_mano


def process_hanco(args, mano):
    import cv2
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    model, apply_scaling, pred_to_mano = load_hanco_network(args.contra_hand_dir)
    model = model.to(device)

    sequences = sorted(os.listdir(os.path.join(args.hanco_dir, 'rgb')))
    if args.sequences:
        sequences = [s for s in sequences if s in args.sequences]
    for sequence in tqdm(sequences):
        image_dir = os.path.join(args.hanco_dir, 'rgb', sequence, 'cam0')
        frames = sorted(f.split('.')[0] for f in os.listdir(image_dir))
        if len(frames) < NUM_FRAMES:
            continue
        split = 'train' if int(sequence) < 1400 else 'test'
        save_dir = os.path.join(args.out_dir, split, 'HanCo', sequence)
        os.makedirs(save_dir, exist_ok=True)

        multiple = len(frames) // NUM_FRAMES
        starts = np.arange(multiple) * (len(frames) // multiple)
        ends = np.append(starts[1:], len(frames))
        for idx, (start, end) in enumerate(zip(starts, ends)):
            images, cameras = [], []
            for frame in frames[start:end]:
                image = cv2.imread(os.path.join(image_dir, frame + '.jpg'))
                images.append(np.transpose(image[:, :, ::-1], [2, 0, 1]).astype(np.float32) / 255. - 0.5)
                with open(os.path.join(args.hanco_dir, 'calib', sequence, frame + '.json')) as f:
                    cameras.append(json.load(f)['K'][args.hanco_calib_index])
            with torch.no_grad():
                theta = apply_scaling(model(torch.from_numpy(np.stack(images)).to(device)))
                pose, shape, trans = pred_to_mano(theta, torch.tensor(cameras, dtype=torch.float32, device=device))
            # The shape of the first frame is used for the whole sequence.
            save_sequence(os.path.join(save_dir, '%s_%02d.npz' % (sequence, idx)), mano,
                          pose.cpu().numpy(), shape[0].cpu().numpy(), trans[:, 0].cpu().numpy())


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('source', choices=['interhand', 'hanco'])
    parser.add_argument('--interhand_dir', default='raw_data/InterHand2.6M/annotations')
    parser.add_argument('--hanco_dir', default='raw_data/HanCo')
    parser.add_argument('--contra_hand_dir', default='raw_data/contra-hand')
    parser.add_argument('--hanco_calib_index', type=int, default=3,
                        help='index of the intrinsics in the calibration file (3 in the original script; '
                             'it only affects the stored translation, not the point clouds)')
    parser.add_argument('--sequences', nargs='*', help='HanCo sequence ids to process (default: all)')
    parser.add_argument('--out_dir', default='data/hand')
    parser.add_argument('--mano_dir', default='data/models')
    args = parser.parse_args()

    np.random.seed(0)
    mano = ManoLayer(mano_root=args.mano_dir, use_pca=False, ncomps=45, flat_hand_mean=False, center_idx=9)
    if args.source == 'interhand':
        process_interhand(args, mano)
    else:
        process_hanco(args, mano)


if __name__ == '__main__':
    main()
