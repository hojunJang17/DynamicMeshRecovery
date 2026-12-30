"""Convert Berkeley MHAD Kinect recordings to point cloud sequences (real test data).

Usage (from the repository root):
    python data/preprocess_mhad.py --mhad_dir raw_data/BerkeleyMHAD --out_dir data/human_mhad_partial

Expected folders in <mhad_dir>: Calibration, Kinect (Correspondences, Kin01, Kin02) and
Mocap (SkeletalData). MHAD has no SMPL annotation, so body_pose, body_shape and trans are zeros
and only the point clouds and the skeleton joints are meaningful.
"""
import argparse
import os
import re
import sys
from glob import glob
from multiprocessing import Pool

os.environ.setdefault('OMP_NUM_THREADS', '1')   # one thread per worker process

import cv2
import numpy as np
import open3d
from tqdm import tqdm

NUM_FRAMES = 40
FRAME_STEP = 3              # 30 fps Kinect frames to 10 fps
MAX_DEPTH = 3500            # mm
# Skeleton nodes (end sites included) used as joints, followed by the two hands repeated,
# which gives 24 joints as in SMPL.
JOINT_IDS = np.array([1, 2, 3, 4, 5, 6, 8, 9, 11, 13, 15, 16, 18, 20, 22, 24, 26, 27, 29, 31, 33, 34]) - 1
HAND_IDS = [9, 13]


def read_calibration(folder, kinect):
    """Intrinsics and world-to-camera transform (mm) of one Kinect."""
    text = open(os.path.join(folder, "camcfg_k%02d.yml" % kinect)).read()
    block = text[text.index("K: !!opencv-matrix"):]
    values = block[block.index("[") + 1:block.index("]")]
    intrinsic = np.array([float(x) for x in values.replace("\n", " ").split(",")]).reshape(3, 3)
    text = open(os.path.join(folder, "RwTw_k%02d.txt" % kinect)).read()
    rotation = np.array(re.search(r"Rw=([^\n]*)", text).group(1).split(), dtype=float).reshape(3, 3)
    translation = np.array(re.search(r"Tw=([^\n]*)", text).group(1).split(), dtype=float)
    return intrinsic, rotation, translation


def axis_rotation(axis, angle):
    """Rotation matrices (T, 3, 3) around a coordinate axis for angles (T,) in degrees."""
    angle = np.deg2rad(angle)
    c, s = np.cos(angle), np.sin(angle)
    i, j = {"X": (1, 2), "Y": (2, 0), "Z": (0, 1)}[axis]
    matrix = np.tile(np.eye(3), (len(angle), 1, 1))
    matrix[:, i, i], matrix[:, i, j], matrix[:, j, i], matrix[:, j, j] = c, -s, s, c
    return matrix


def read_bvh_joints(path):
    """World positions (T, J, 3) in mm of every BVH node, end sites included."""
    lines = open(path).read().split("\n")
    nodes, stack, i = [], [], 0
    while not lines[i].strip().startswith("MOTION"):
        token = lines[i].split()
        if token and token[0] in ("ROOT", "JOINT", "End"):
            nodes.append(dict(parent=stack[-1] if stack else -1, channels=[]))
        elif token and token[0] == "{":
            stack.append(len(nodes) - 1)
        elif token and token[0] == "}":
            stack.pop()
        elif token and token[0] == "OFFSET":
            nodes[-1]["offset"] = np.array(token[1:4], dtype=float)
        elif token and token[0] == "CHANNELS":
            nodes[-1]["channels"] = token[2:]
        i += 1
    motion = np.array([line.split() for line in lines[i + 3:] if line.strip()], dtype=float)

    rotations, positions, column = [], [], 0
    for node in nodes:
        offset = np.tile(node["offset"], (len(motion), 1))
        rotation = np.tile(np.eye(3), (len(motion), 1, 1))
        for channel in node["channels"]:
            if channel.endswith("position"):
                offset[:, "XYZ".index(channel[0])] = motion[:, column]
            else:
                rotation = rotation @ axis_rotation(channel[0], motion[:, column])
            column += 1
        if node["parent"] < 0:
            positions.append(offset)
            rotations.append(rotation)
        else:
            parent = node["parent"]
            positions.append(positions[parent] + np.einsum("tij,tj->ti", rotations[parent], offset))
            rotations.append(rotations[parent] @ rotation)
    return np.stack(positions, axis=1) * 10.


def to_body_frame(x):
    """MHAD world frame in mm to a z-up frame in meters."""
    x = x / 1000.
    return np.stack([x[..., 0] - 0.5, x[..., 2], x[..., 1]], axis=-1)


def segment_person(points, joints):
    """Remove the floor and everything outside the box around the joints."""
    cloud = open3d.geometry.PointCloud(open3d.utility.Vector3dVector(points))
    # The original script used ransac_n=100 with an older Open3D; since the RANSAC of newer versions
    # then picks a wrong plane, the plane is fitted to 3 points, which gives the same floor.
    _, index = cloud.segment_plane(0.1, 3, 1000)
    points = np.asarray(cloud.select_by_index(index, True).points)
    inside = np.logical_and(points <= joints.max(0) + 0.5, points >= joints.min(0) - 0.5).all(1)
    return points[inside]


def process(job):
    args, subject, action, repetition, kinect = job
    name = "s%02d_a%02d_r%02d" % (subject, action, repetition)
    correspondence = os.path.join(args.mhad_dir, "Kinect", "Correspondences", "corr_moc_kin01_%s.txt" % name)
    if not os.path.exists(correspondence):
        return
    np.random.seed(subject * 10000 + action * 100 + repetition * 10 + kinect)
    open3d.utility.random.seed(0)
    mocap_frames = np.loadtxt(correspondence)[:, 2].astype(int)
    skeleton = read_bvh_joints(os.path.join(args.mhad_dir, "Mocap", "SkeletalData", "skl_%s.bvh" % name))
    intrinsic, rotation, translation = read_calibration(os.path.join(args.mhad_dir, "Calibration"), kinect)
    v, u = np.mgrid[:480, :640]

    points, joints = [], []
    for i in range(0, len(mocap_frames), FRAME_STEP):
        depth_path = os.path.join(args.mhad_dir, "Kinect", "Kin%02d" % kinect, "S%02d" % subject, "A%02d" % action,
                                  "R%02d" % repetition, "kin_k%02d_%s_depth_%05d.pgm" % (kinect, name, i))
        if not os.path.exists(depth_path) or mocap_frames[i] >= len(skeleton):
            continue
        depth = cv2.imread(depth_path, cv2.IMREAD_UNCHANGED).astype(float)
        valid = np.logical_and(depth > 0, depth <= MAX_DEPTH)
        z = depth[valid]
        # Pixel coordinates start at 1 as in the original MATLAB code.
        cloud = np.stack([(u[valid] + 1 - intrinsic[0, 2]) * z / intrinsic[0, 0],
                          (v[valid] + 1 - intrinsic[1, 2]) * z / intrinsic[1, 1], z], axis=-1)
        cloud = to_body_frame((cloud - translation) @ rotation)
        cloud = cloud[np.random.permutation(len(cloud))[:20000]]
        joint = to_body_frame(skeleton[mocap_frames[i]][JOINT_IDS])
        person = segment_person(cloud, joint)
        if len(person) == 0:
            continue
        if len(person) < args.num_points:
            index = np.random.randint(0, len(person), args.num_points)
        else:
            index = np.random.permutation(len(person))[:args.num_points]
        points.append(person[index])
        joints.append(np.concatenate([joint, joint[HAND_IDS]]))

    if len(points) < NUM_FRAMES:
        return
    points, joints = np.stack(points), np.stack(joints)
    save_dir = os.path.join(args.out_dir, "test", "mhad", "%02d" % subject)
    os.makedirs(save_dir, exist_ok=True)
    np.savez_compressed(os.path.join(save_dir, "%02d_%02d_%02d_DD%d.npz" % (subject, action, repetition, kinect)),
                        points=points, partial_points=points, joints=joints,
                        body_pose=np.zeros((len(points), 66)), body_shape=np.zeros((len(points), 10)),
                        trans=np.zeros((len(points), 3)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mhad_dir", default="raw_data/BerkeleyMHAD")
    parser.add_argument("--out_dir", default="data/human_mhad_partial")
    parser.add_argument("--subjects", type=int, nargs="*", default=list(range(1, 13)))
    parser.add_argument("--actions", type=int, nargs="*", default=list(range(1, 12)))
    parser.add_argument("--repetitions", type=int, nargs="*", default=list(range(1, 6)))
    parser.add_argument("--num_points", type=int, default=2048)
    parser.add_argument("--num_workers", type=int, default=4)
    args = parser.parse_args()

    if not glob(os.path.join(args.mhad_dir, "Kinect", "Correspondences", "*.txt")):
        sys.exit("No Kinect correspondence file found in %s" % args.mhad_dir)
    for split in ("train", "test"):
        os.makedirs(os.path.join(args.out_dir, split), exist_ok=True)
    jobs = [(args, s, a, r, k) for s in args.subjects for a in args.actions for r in args.repetitions for k in (1, 2)]
    with Pool(args.num_workers) as pool:
        for _ in tqdm(pool.imap_unordered(process, jobs), total=len(jobs)):
            pass


if __name__ == "__main__":
    main()
