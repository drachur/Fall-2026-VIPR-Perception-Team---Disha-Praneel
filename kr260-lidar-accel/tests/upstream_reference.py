"""Verbatim copies of the upstream LiDAR preprocessing, used only as test oracles.

TransFuser (MIT License, Copyright (c) 2022 Autonomous Vision Group)
  autonomousvision/transfuser@21bdb7eaf3aa9fa95219329883d520b3d48e4892
  team_code_transfuser/data.py::lidar_to_histogram_features
InterFuser (Apache License 2.0, opendilab)
  opendilab/InterFuser@f0be8ea294c49a59febaa032dd6da40b475e3657
  leaderboard/team_code/utils.py::lidar_to_histogram_features, transform_2d_points
Only formatting/naming changed; arithmetic is untouched.
"""
import numpy as np


def transfuser_lidar_to_histogram_features(lidar):
    def splat_points(point_cloud):
        pixels_per_meter = 8
        hist_max_per_pixel = 5
        x_meters_max = 16
        y_meters_max = 32
        xbins = np.linspace(-x_meters_max, x_meters_max, 32*pixels_per_meter+1)
        ybins = np.linspace(-y_meters_max, 0, 32*pixels_per_meter+1)
        hist = np.histogramdd(point_cloud[..., :2], bins=(xbins, ybins))[0]
        hist[hist>hist_max_per_pixel] = hist_max_per_pixel
        overhead_splat = hist/hist_max_per_pixel
        return overhead_splat

    below = lidar[lidar[...,2]<=-2.3]
    above = lidar[lidar[...,2]>-2.3]
    below_features = splat_points(below)
    above_features = splat_points(above)
    features = np.stack([above_features, below_features], axis=-1)
    features = np.transpose(features, (2, 0, 1)).astype(np.float32)
    features = np.rot90(features, -1, axes=(1,2)).copy()
    return features


def transfuser_prepare_lidar(raw_xyz):
    """submission_agent.prepare_lidar without the torch/cuda wrapping."""
    lidar_transformed = raw_xyz.copy()
    lidar_transformed[:, 1] *= -1
    return transfuser_lidar_to_histogram_features(lidar_transformed)


def interfuser_lidar_to_histogram_features(lidar, crop=256):
    def splat_points(point_cloud):
        pixels_per_meter = 8
        hist_max_per_pixel = 5
        x_meters_max = 14
        y_meters_max = 28
        xbins = np.linspace(-2*x_meters_max, 2*x_meters_max+1, 2*x_meters_max*pixels_per_meter+1)
        ybins = np.linspace(-y_meters_max, 0, y_meters_max*pixels_per_meter+1)
        hist = np.histogramdd(point_cloud[...,:2], bins=(xbins, ybins))[0]
        hist[hist>hist_max_per_pixel] = hist_max_per_pixel
        overhead_splat = hist/hist_max_per_pixel
        return overhead_splat

    below = lidar[lidar[...,2]<=-2.0]
    above = lidar[lidar[...,2]>-2.0]
    below_features = splat_points(below)
    above_features = splat_points(above)
    total_features = below_features + above_features
    features = np.stack([below_features, above_features, total_features], axis=-1)
    features = np.transpose(features, (2, 0, 1)).astype(np.float32)
    return features


def interfuser_transform_2d_points(xyz, r1, t1_x, t1_y, r2, t2_x, t2_y):
    xy1 = xyz.copy()
    xy1[:,2] = 1
    c, s = np.cos(r1), np.sin(r1)
    r1_to_world = np.matrix([[c, s, t1_x], [-s, c, t1_y], [0, 0, 1]])
    world = np.asarray(r1_to_world @ xy1.T)
    c, s = np.cos(r2), np.sin(r2)
    r2_to_world = np.matrix([[c, s, t2_x], [-s, c, t2_y], [0, 0, 1]])
    world_to_r2 = np.linalg.inv(r2_to_world)
    out = np.asarray(world_to_r2 @ world).T
    out[:,2] = xyz[:,2]
    return out


def interfuser_tick_lidar(raw_xyz, compass, pos, apply_transform=True):
    """interfuser_agent.tick() LiDAR lines (without the every-2-steps hold)."""
    lidar_unprocessed = raw_xyz[:, :3].copy()
    lidar_unprocessed[:, 1] *= -1
    if apply_transform:
        lidar_unprocessed = interfuser_transform_2d_points(
            lidar_unprocessed, np.pi / 2 - compass, -pos[0], -pos[1],
            np.pi / 2 - compass, -pos[0], -pos[1])
    return interfuser_lidar_to_histogram_features(lidar_unprocessed, crop=224)
