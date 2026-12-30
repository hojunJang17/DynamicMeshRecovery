"""Render single-view point cloud sequences of the hand test split (input of the feature follower).

Usage (from the repository root):
    python data/preprocess_partial_hand.py --hand_dir data/hand --out_dir data/hand_partial

The sequences not used by the kinematics learner are split again: InterHand2.6M capture 0
becomes the test split of the feature follower and everything else its train split.
Each sequence is rendered from one of the five cameras in data/hand_views.
"""
import argparse
import os
import sys
from glob import glob
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')   # one thread per worker process

import numpy as np
import open3d
import torch
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'dataset'))
from depth_utils import render_partial_points, resample

mano = None
views = None


def init_worker(mano_dir):
    global mano, views
    from manopth.manolayer import ManoLayer
    torch.set_num_threads(1)
    mano = ManoLayer(mano_root=mano_dir, use_pca=False, ncomps=45, flat_hand_mean=False, center_idx=9)
    views = [open3d.io.read_pinhole_camera_parameters(p)
             for p in sorted(glob(os.path.join(ROOT, 'data', 'hand_views', 'view_*.json')))]


def process(job):
    path, save_path, num_points, seed = job
    np.random.seed(seed)
    data = dict(np.load(path))
    with torch.no_grad():
        vertices, _ = mano(*[torch.from_numpy(data[k]).float() for k in ('body_pose', 'body_shape', 'trans')])
    vertices = vertices.numpy() * 10
    vertices = np.stack([vertices[..., 2], vertices[..., 1], -vertices[..., 0]], -1)
    faces = mano.th_faces.numpy()

    camera = views[np.random.randint(len(views))]
    width, height = camera.intrinsic.width, camera.intrinsic.height
    data['partial_points'] = np.stack([
        resample(render_partial_points(v, faces, camera.intrinsic.intrinsic_matrix, camera.extrinsic, width, height),
                 num_points) for v in vertices])
    np.savez_compressed(save_path, **data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--hand_dir', default='data/hand')
    parser.add_argument('--out_dir', default='data/hand_partial')
    parser.add_argument('--mano_dir', default='data/models')
    parser.add_argument('--num_points', type=int, default=2500)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    args = parser.parse_args()

    paths = sorted(glob(os.path.join(args.hand_dir, 'test', '*', '*', '*.npz')))
    if not paths:
        sys.exit('No sequence found in %s/test' % args.hand_dir)
    jobs = []
    for i, path in enumerate(paths):
        source, sequence, name = path.split(os.sep)[-3:]
        split = 'test' if (source, sequence) == ('InterHand', '0') else 'train'
        save_dir = os.path.join(args.out_dir, split, source, sequence)
        os.makedirs(save_dir, exist_ok=True)
        jobs.append((path, os.path.join(save_dir, name), args.num_points, args.seed + i))
    with Pool(args.num_workers, init_worker, (args.mano_dir,)) as pool:
        for _ in tqdm(pool.imap_unordered(process, jobs), total=len(jobs)):
            pass


if __name__ == '__main__':
    main()
