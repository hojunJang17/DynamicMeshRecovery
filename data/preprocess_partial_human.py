"""Render single-view point cloud sequences of AMASS CMU motions (input of the feature follower).

NOTE: this script is a re-implementation with Open3D, not the code used for the paper. The paper
used the Blender pipeline of SURREAL and the depth-to-point conversion of VoteHMR, which we cannot
redistribute. The settings below are the ones we gave to that pipeline:
    - 10 fps clips of 50 frames, cut three times with a stride of 50, 30 and 70 frames
    - clips with fewer than 40 frames are dropped
    - male or female SMPL body chosen at random, and a random heading, for every clip
    - 320 x 240 image, 60 mm lens on a 32 mm sensor, static camera level with the pelvis of the
      first frame, at a distance of N(8, 1) - 1 m
    - 5000 points drawn at random from the depth map
What differs: the motions and body shapes come from AMASS instead of the CMU fits shipped with
SURREAL, the mesh is rendered without clothing texture, and the split is made by motion file
instead of by clip. The resulting files are therefore not identical to those of the paper.

Usage (from the repository root):
    python data/preprocess_partial_human.py --amass_dir raw_data/amass --out_dir data/human_partial
"""
import argparse
import os
import sys
from glob import glob
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')   # one thread per worker process

import numpy as np
import torch
import trimesh
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, 'data'))
sys.path.insert(0, os.path.join(ROOT, 'src', 'dataset'))
from depth_utils import render_partial_points, resample
from preprocess_full_human import FPS, NUM_BETAS, NUM_FRAMES, load_motion

WINDOW = 5 * FPS                # clips of 5 seconds
STRIDES = [50, 30, 70]          # one pass over all motions per stride
WIDTH, HEIGHT = 320, 240
FOCAL = WIDTH * 60. / 32.       # SURREAL: 60 mm lens on a 32 mm wide sensor
INTRINSIC = np.array([[FOCAL, 0, WIDTH / 2.], [0, FOCAL, HEIGHT / 2.], [0, 0, 1]])

body_models = None
args = None


def init_worker(parsed_args):
    global body_models, args
    from human_body_prior.body_model.body_model import BodyModel
    torch.set_num_threads(1)
    args = parsed_args
    body_models = [BodyModel(bm_fname=path, num_betas=NUM_BETAS) for path in args.smpl_paths]


def random_extrinsic(pelvis):
    """World-to-camera matrix of a horizontal camera that faces `pelvis` from a random side."""
    heading = np.random.uniform(0, 2 * np.pi)
    distance = np.random.normal(8., 1.) - 1.
    forward = np.array([np.cos(heading), np.sin(heading), 0.])
    down = np.array([0., 0., -1.])
    rotation = np.stack([np.cross(down, forward), down, forward])
    position = pelvis - distance * forward
    extrinsic = np.eye(4)
    extrinsic[:3, :3] = rotation
    extrinsic[:3, 3] = -rotation @ position
    return extrinsic


def split_clips(length):
    """(pass, start, end) of every clip; clips shorter than NUM_FRAMES are dropped."""
    return [(run, start, min(start + WINDOW, length))
            for run, stride in enumerate(STRIDES)
            for start in range(0, length - NUM_FRAMES + 1, stride)]


def process(job):
    path, save_prefix, seed = job
    motion = load_motion(path)
    if isinstance(motion, str):
        return path, motion
    poses, trans, betas, rate, _ = motion
    np.random.seed(seed)
    poses, trans = poses[::rate, :66], trans[::rate]

    for run, start, end in split_clips(len(poses)):
        save_path = '%s_run%d_%d.npz' % (save_prefix, run, start)
        if os.path.exists(save_path) and not args.overwrite:
            continue
        pose, tran = poses[start:end], trans[start:end]
        beta = np.repeat(betas[None], len(pose), axis=0)
        body_model = body_models[np.random.randint(len(body_models))]
        with torch.no_grad():
            body = body_model(root_orient=torch.from_numpy(pose[:, :3]).float(),
                              pose_body=torch.from_numpy(pose[:, 3:66]).float(),
                              trans=torch.from_numpy(tran).float(),
                              betas=torch.from_numpy(beta).float())
        vertices, joints, faces = body.v.numpy(), body.Jtr.numpy(), body.f.numpy()

        extrinsic = random_extrinsic(joints[0, 0])
        points, partial_points = [], []
        for v in vertices:
            visible = render_partial_points(v, faces, INTRINSIC, extrinsic, WIDTH, HEIGHT)
            if len(visible) == 0:
                break
            partial_points.append(resample(visible, args.num_partial_points, farthest=False))
            points.append(trimesh.sample.sample_surface(trimesh.Trimesh(v, faces, process=False), args.num_points)[0])
        if len(partial_points) != len(vertices):
            continue            # the body left the image

        np.savez_compressed(save_path,
                            points=np.stack(points),
                            partial_points=np.stack(partial_points),
                            joints=joints.astype(float),
                            body_pose=pose,
                            body_shape=beta.astype(np.float32),
                            trans=tran.astype(np.float32))
    return path, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--amass_dir', default='raw_data/amass')
    parser.add_argument('--out_dir', default='data/human_partial')
    parser.add_argument('--smpl_paths', nargs='+', default=[
        'data/models/basicmodel_m_lbs_10_207_0_v1.1.0.pkl', 'data/models/basicmodel_f_lbs_10_207_0_v1.1.0.pkl'],
        help='one of these body models is picked at random for every clip')
    parser.add_argument('--dataset', default='CMU')
    parser.add_argument('--num_points', type=int, default=2048)
    parser.add_argument('--num_partial_points', type=int, default=5000)
    parser.add_argument('--num_test_motions', type=int, default=200,
                        help='number of randomly chosen motion files kept for the test split')
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--limit', type=int, help='process only the first N files (for a quick check)')
    parser.add_argument('--overwrite', action='store_true')
    parsed = parser.parse_args()

    paths = sorted(glob(os.path.join(parsed.amass_dir, parsed.dataset, '*', '*.npz')))[:parsed.limit]
    if not paths:
        sys.exit('No motion found in %s' % os.path.join(parsed.amass_dir, parsed.dataset))
    # Split by motion file, so that windows of one motion never end up in both splits.
    order = np.random.RandomState(parsed.seed).permutation(len(paths))
    test = set(order[:min(parsed.num_test_motions, max(len(paths) // 10, 1))])

    jobs = []
    for i, path in enumerate(paths):
        subject = os.path.basename(os.path.dirname(path))
        save_dir = os.path.join(parsed.out_dir, 'test' if i in test else 'train', parsed.dataset, subject)
        os.makedirs(save_dir, exist_ok=True)
        jobs.append((path, os.path.join(save_dir, os.path.basename(path)[:-len('.npz')]), parsed.seed + i))

    skipped = {}
    with Pool(parsed.num_workers, init_worker, (parsed,)) as pool:
        for path, reason in tqdm(pool.imap_unordered(process, jobs), total=len(jobs)):
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
    for reason, count in sorted(skipped.items()):
        print('skipped %d files: %s' % (count, reason))


if __name__ == '__main__':
    main()
