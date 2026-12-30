"""Sample full point cloud sequences from AMASS motions (input of the kinematics learner).

Usage (from the repository root):
    python data/preprocess_full_human.py --amass_dir raw_data/amass --out_dir data/human

AMASS files are expected at <amass_dir>/<dataset>/<subject>/<motion>.npz. The CMU subset
is written to the test split and every other subset to the train split.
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
sys.path.insert(0, os.path.join(ROOT, 'src', 'dataset'))

FPS = 10
NUM_FRAMES = 40
NUM_BETAS = 10

body_model = None
args = None


def init_worker(parsed_args):
    global body_model, args
    from human_body_prior.body_model.body_model import BodyModel
    torch.set_num_threads(1)
    args = parsed_args
    body_model = BodyModel(bm_fname=args.smpl_path, num_betas=NUM_BETAS)


def load_motion(path, fps=FPS):
    """Return (poses, trans, betas, rate, length), or the reason why the file is skipped."""
    bdata = np.load(path, allow_pickle=True)
    if 'trans' not in bdata.files or 'poses' not in bdata.files:
        return 'not a motion file'
    if 'mocap_framerate' in bdata.files:
        framerate = bdata['mocap_framerate']
    elif 'mocap_frame_rate' in bdata.files:
        framerate = bdata['mocap_frame_rate']
    else:
        return 'no frame rate'
    framerate = int(np.round(framerate))
    if framerate % fps != 0:
        return 'frame rate %d is not a multiple of %d' % (framerate, fps)

    rate = framerate // fps
    length = len(bdata['trans'])
    if length < rate * NUM_FRAMES:
        return 'too short'
    return bdata['poses'], bdata['trans'], bdata['betas'][:NUM_BETAS], rate, length


def split_windows(length, rate):
    """Cut a motion into windows of 2 * NUM_FRAMES; the last window keeps the remainder."""
    window = 2 * NUM_FRAMES * rate
    if length >= 3 * NUM_FRAMES * rate:
        starts = np.arange((length - NUM_FRAMES * rate) // window) * window
        ends = starts + window
        ends[-1] = length
    else:
        starts, ends = np.array([0]), np.array([length])
    return starts, ends


def process(job):
    path, save_prefix, seed = job
    motion = load_motion(path)
    if isinstance(motion, str):
        return path, motion
    poses, trans, betas, rate, length = motion
    np.random.seed(seed)

    for idx, (start, end) in enumerate(zip(*split_windows(length, rate))):
        save_path = '%s_%d.npz' % (save_prefix, idx)
        if os.path.exists(save_path) and not args.overwrite:
            continue
        pose = poses[start:end:rate, :66]
        tran = trans[start:end:rate]
        beta = np.repeat(betas[None], len(pose), axis=0)

        with torch.no_grad():
            body = body_model(root_orient=torch.from_numpy(pose[:, :3]).float(),
                              pose_body=torch.from_numpy(pose[:, 3:66]).float(),
                              trans=torch.from_numpy(tran).float(),
                              betas=torch.from_numpy(beta).float())
        vertices, faces = body.v.numpy(), body.f.numpy()
        points = np.stack([
            trimesh.sample.sample_surface(trimesh.Trimesh(v, faces, process=False), args.num_points)[0]
            for v in vertices])

        np.savez_compressed(save_path,
                            points=points,
                            joints=body.Jtr.numpy().astype(float),
                            body_pose=pose,
                            body_shape=beta.astype(np.float32),
                            trans=tran.astype(np.float32))
    return path, None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--amass_dir', default='raw_data/amass')
    parser.add_argument('--out_dir', default='data/human')
    parser.add_argument('--smpl_path', default='data/models/basicmodel_neutral_lbs_10_207_0_v1.1.0.pkl')
    parser.add_argument('--datasets', nargs='*', help='subsets to process (default: every folder in amass_dir)')
    parser.add_argument('--num_points', type=int, default=1024)
    parser.add_argument('--num_workers', type=int, default=4)
    parser.add_argument('--limit', type=int, help='process only the first N files of each subset (for a quick check)')
    parser.add_argument('--overwrite', action='store_true')
    parsed = parser.parse_args()

    names = parsed.datasets or sorted(d for d in os.listdir(parsed.amass_dir)
                                      if os.path.isdir(os.path.join(parsed.amass_dir, d)))
    jobs = []
    for name in names:
        split = 'test' if 'CMU' in name else 'train'
        paths = sorted(glob(os.path.join(parsed.amass_dir, name, '*', '*.npz')))
        if not paths:
            print('No motion found in %s' % os.path.join(parsed.amass_dir, name))
        for path in paths[:parsed.limit]:
            subject = os.path.basename(os.path.dirname(path))
            save_dir = os.path.join(parsed.out_dir, split, name, subject)
            os.makedirs(save_dir, exist_ok=True)
            jobs.append((path, os.path.join(save_dir, os.path.basename(path)[:-len('.npz')]), len(jobs)))
    # The data loader expects both split folders to exist.
    for split in ('train', 'test'):
        os.makedirs(os.path.join(parsed.out_dir, split), exist_ok=True)

    skipped = {}
    with Pool(parsed.num_workers, init_worker, (parsed,)) as pool:
        for path, reason in tqdm(pool.imap_unordered(process, jobs), total=len(jobs)):
            if reason:
                skipped[reason] = skipped.get(reason, 0) + 1
    for reason, count in sorted(skipped.items()):
        print('skipped %d files: %s' % (count, reason))


if __name__ == '__main__':
    main()
