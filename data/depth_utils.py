"""Render a mesh from one viewpoint and back-project the depth map to a point cloud."""
import numpy as np
import open3d


def render_partial_points(vertices, faces, intrinsic, extrinsic, width, height):
    """Points of the mesh surface visible from a pinhole camera, in the mesh coordinate frame.

    Ray casting is used instead of the Open3D visualizer, so no display is needed.
    """
    scene = open3d.t.geometry.RaycastingScene()
    scene.add_triangles(open3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
                        open3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)))
    rays = scene.create_rays_pinhole(open3d.core.Tensor(np.asarray(intrinsic, dtype=np.float64)),
                                     open3d.core.Tensor(np.asarray(extrinsic, dtype=np.float64)),
                                     width, height)
    depth = scene.cast_rays(rays, nthreads=1)['t_hit'].numpy()
    hit = np.isfinite(depth)
    rays = rays.numpy()[hit]
    return rays[:, :3] + rays[:, 3:] * depth[hit][:, None]


def resample(points, num_points, farthest=True):
    """Pick `num_points` points (farthest point or random sampling); repeat points if there are too few."""
    if len(points) >= num_points:
        if not farthest:
            return points[np.random.choice(len(points), num_points, replace=False)]
        cloud = open3d.geometry.PointCloud(open3d.utility.Vector3dVector(points.astype(np.float64)))
        return np.asarray(cloud.farthest_point_down_sample(num_points).points)
    extra = np.random.randint(0, len(points), num_points - len(points))
    return np.concatenate([points, points[extra]], axis=0)
