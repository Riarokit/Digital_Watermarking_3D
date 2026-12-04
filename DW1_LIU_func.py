"""Liu et al. (2018), ball-ring distribution watermark.

論文の未指定部分: 点群の符号付き曲率は近傍二次曲面で推定し、法線は
近傍伝播後に重心から外向きに揃える。開曲面や複数成分では向きが不定。
式(7)の指数範囲と式(9)の不等号は本文と矛盾するため本文を採用する。
抽出方式は保存中心、対応付けによる中心再構築、対応点の半径差を選択できる。
対応付けは座標系が概ね一致することを前提とし、大きな剛体変換の位置合わせは行わない。
"""
from dataclasses import dataclass, field
import hashlib

import numpy as np
import open3d as o3d
from scipy.optimize import brentq
from scipy.spatial import cKDTree


@dataclass
class LiuWatermarkKey:
    reference_means: np.ndarray
    carrier_counts: np.ndarray
    original_counts: np.ndarray
    center: np.ndarray
    ring_edges: np.ndarray
    feature_mask: np.ndarray
    exponent_one: float
    exponent_zero: float
    neighbors: int
    strength: float
    psnr: float
    correspondence_cache: dict = field(default_factory=dict, repr=False)


def _validate(points):
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 10 or not np.isfinite(points).all():
        raise ValueError('points must be finite and have shape (N, 3), N >= 10')
    return points


def estimate_signed_curvature(points, neighbors=24):
    """局所二次曲面の平均曲率。負を凹部とする。"""
    points = _validate(points)
    k = min(int(neighbors), len(points) - 1)
    if k < 9:
        raise ValueError('neighbors must be at least 9')
    cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(points))
    cloud.estimate_normals(o3d.geometry.KDTreeSearchParamKNN(knn=k + 1))
    cloud.orient_normals_consistent_tangent_plane(min(k, len(points) - 1))
    normals = np.asarray(cloud.normals).copy()
    if np.sum(np.einsum('ij,ij->i', normals, points - points.mean(axis=0))) < 0:
        normals *= -1
    indices = cKDTree(points).query(points, k=k + 1)[1][:, 1:]
    delta = points[indices] - points[:, None, :]
    curvature = np.empty(len(points))
    for i, normal in enumerate(normals):
        axis = np.eye(3)[np.argmin(np.abs(normal))]
        u = np.cross(normal, axis)
        u /= np.linalg.norm(u)
        v = np.cross(normal, u)
        x, y, z = delta[i] @ u, delta[i] @ v, delta[i] @ normal
        design = np.column_stack((x*x, x*y, y*y, x, y, np.ones(k)))
        coef, _, rank, _ = np.linalg.lstsq(design, z, rcond=None)
        if rank < 6:
            raise ValueError(f'二次曲面の推定が不安定です: vertex {i}')
        a, b, c, d, e = coef[:5]
        # 外向き法線に対し凸面を正とする符号規約。
        curvature[i] = -((1 + e*e)*2*a - 2*d*e*b + (1 + d*d)*2*c) / (2*(1+d*d+e*e)**1.5)
    return curvature


def _rings(points, center, count):
    radii = np.linalg.norm(points - center, axis=1)
    lo, hi = float(radii.min()), float(radii.max())
    if hi <= lo:
        raise ValueError('半径範囲がゼロです')
    scaled = (radii - lo) / (hi - lo) * count
    index = np.minimum(scaled.astype(int), count - 1)
    local = scaled - index
    return radii, index, local, (hi - lo) / count


def embed_watermark_liu(points, watermark_bits, target_psnr=60.0, neighbors=24):
    """論文の半径ヒストグラム写像。強度は座標 PSNR で校正する。"""
    points = _validate(points)
    bits = np.asarray(watermark_bits)
    if bits.ndim != 1 or not len(bits) or not np.isin(bits, [0, 1]).all():
        raise ValueError('watermark_bits must be a nonempty binary vector')
    if not np.isfinite(target_psnr):
        raise ValueError('target_psnr must be finite')
    feature = estimate_signed_curvature(points, neighbors) < 0
    if not feature.any() or feature.all():
        raise ValueError('曲率分類で両方の頂点群が必要です')
    center = points[~feature].mean(axis=0)
    radii, ring, local, width = _rings(points, center, len(bits))
    counts = np.bincount(ring, minlength=len(bits))
    carriers = np.bincount(ring[feature], minlength=len(bits))
    means = np.divide(np.bincount(ring, weights=local, minlength=len(bits)), counts,
                      out=np.full(len(bits), np.nan), where=counts > 0)
    peak = np.linalg.norm(np.ptp(points, axis=0))
    target_mse = peak**2 * 10**(-target_psnr / 10)

    def make_marked(strength):
        exponent = np.where(bits[ring] == 1, np.exp(-strength), np.exp(strength))
        new_r = radii.copy()
        new_r[feature] += width * (local[feature] ** exponent[feature] - local[feature])
        scale = np.divide(new_r, radii, out=np.ones_like(radii), where=radii > 0)
        return center + (points - center) * scale[:, None]

    def difference(strength):
        return np.mean(np.sum((make_marked(strength) - points)**2, axis=1)) - target_mse

    upper = 0.25
    while upper < 16 and difference(upper) < 0:
        upper *= 2
    if difference(upper) < 0:
        raise ValueError('指定 PSNR の歪みに到達できません。リング数や点数を確認してください。')
    strength = brentq(difference, 0, upper)
    marked = make_marked(strength)
    mse = np.mean(np.sum((marked-points)**2, axis=1))
    psnr = 10*np.log10(peak**2/mse)
    edges = np.linspace(float(radii.min()), float(radii.max()), len(bits) + 1)
    key = LiuWatermarkKey(means, carriers, counts, center.copy(), edges, feature.copy(),
                          np.exp(-strength), np.exp(strength), int(neighbors),
                          strength, psnr)
    return marked, key


def extract_watermark_liu(points, key, verbose=True, *, extraction_mode='saved',
                          original_points=None, correspondence_mode='coordinate',
                          coordinate_distance_factor=8.0,
                          one_to_one_candidates=None, one_to_one_workers=0):
    """3方式の抽出。対応付け方式は埋込み前点群とキャリア分類を使用。

    saved: 保存中心・境界でリング平均を比較。
    correspondence_center: 対応する非キャリアから中心を再構築し、
        攻撃後点群の半径範囲でリングを作り直して元の平均と比較。
    correspondence_delta: 元リングに属する対応キャリアの半径差を平均。
    対応付けは X1 の index / auto / coordinate / hk / auction / bidir を使用。
    1対1方式は元点群の空間クラスタ内で一意。座標の位置合わせは行わない。
    """
    points = _validate(points)
    n = len(key.reference_means)
    if extraction_mode not in ('saved', 'correspondence_center', 'correspondence_delta'):
        raise ValueError('Invalid extraction_mode')
    if extraction_mode != 'saved':
        if original_points is None:
            raise ValueError('対応付け方式には埋込み前の original_points が必要です')
        original = _validate(original_points)
        feature = np.asarray(key.feature_mask, dtype=bool)
        if feature.shape != (len(original),):
            raise ValueError('元点群の点数と鍵のキャリア分類が一致しません')
        from DW1_X1_func import (
            align_attacked_vertices_to_original, CORRESPONDENCE_MODES,
            ONE_TO_ONE_MODES, ONE_TO_ONE_CANDIDATES,
        )
        if correspondence_mode not in CORRESPONDENCE_MODES:
            raise ValueError(f'correspondence_mode must be one of {CORRESPONDENCE_MODES}')
        labels = None
        effective_mode = correspondence_mode
        if correspondence_mode in ONE_TO_ONE_MODES:
            if len(points) != len(original):
                effective_mode = 'coordinate'
                if verbose:
                    print(f'[Liu {correspondence_mode}] 頂点数が変化したため coordinate に切り替えます: '
                          f'{len(original)} -> {len(points)}')
            else:
                from sklearn.cluster import KMeans
                geometry_hash = hashlib.blake2b(
                    np.ascontiguousarray(original).view(np.uint8), digest_size=16
                ).digest()
                if key.correspondence_cache.get('geometry_hash') != geometry_hash:
                    labels = KMeans(n_clusters=max(1, len(original) // 2000),
                                    random_state=42, n_init=10).fit_predict(original)
                    key.correspondence_cache.clear()
                    key.correspondence_cache.update(geometry_hash=geometry_hash, labels=labels)
                labels = key.correspondence_cache['labels']
        matched, valid_match = align_attacked_vertices_to_original(
            points, original, correspondence_mode=effective_mode, labels=labels,
            coordinate_distance_factor=coordinate_distance_factor,
            one_to_one_candidates=(ONE_TO_ONE_CANDIDATES if one_to_one_candidates is None
                                   else one_to_one_candidates),
            one_to_one_workers=one_to_one_workers, verbose=verbose,
        )
        reference = ~feature & valid_match
        if not np.any(reference):
            raise ValueError('対応する非埋込み頂点がありません')
        original_center = original[~feature].mean(axis=0)
        received_center = matched[reference].mean(axis=0)
        if verbose:
            print(f'[Liu] 対応した非埋込み頂点: {reference.sum()}/{(~feature).sum()}')
        if extraction_mode == 'correspondence_center':
            # 原論文と同様、受信点群の半径範囲を等幅分割する。
            _, ring, local, _ = _rings(points, received_center, n)
            counts = np.bincount(ring, minlength=n)
            means = np.divide(np.bincount(ring, weights=local, minlength=n), counts,
                              out=np.full(n, np.nan), where=counts > 0)
            _, original_ring, original_local, _ = _rings(original, original_center, n)
            original_counts = np.bincount(original_ring, minlength=n)
            reference_means = np.divide(
                np.bincount(original_ring, weights=original_local, minlength=n),
                original_counts, out=np.full(n, np.nan), where=original_counts > 0,
            )
            diff = means - reference_means
            valid = (counts > 0) & (key.carrier_counts > 0) & np.isfinite(reference_means)
        else:
            # 元のリングに属するキャリアについて、対応点の半径差を集約する。
            original_radii, original_ring, _, _ = _rings(original, original_center, n)
            carrier_match = feature & valid_match
            received_radii = np.linalg.norm(matched[carrier_match] - received_center, axis=1)
            delta = received_radii - original_radii[carrier_match]
            counts = np.bincount(original_ring[carrier_match], minlength=n)
            sums = np.bincount(original_ring[carrier_match], weights=delta, minlength=n)
            diff = np.divide(sums, counts, out=np.full(n, np.nan), where=counts > 0)
            valid = counts > 0
        valid &= np.isfinite(diff) & (np.abs(diff) > 1e-14)
        result = np.full(n, -1, dtype=int)
        result[valid] = (diff[valid] > 0).astype(int)
        if verbose:
            print(f'[Liu] {extraction_mode}: 復号不能リング {np.count_nonzero(~valid)}/{n}')
        return result
    edges = np.asarray(key.ring_edges, dtype=float)
    if edges.shape != (n + 1,) or not np.all(np.diff(edges) > 0):
        raise ValueError('保存されたリング境界が不正です')
    radii = np.linalg.norm(points - key.center, axis=1)
    tolerance = 32 * np.finfo(float).eps * max(1.0, abs(edges[-1]))
    inside = (radii >= edges[0] - tolerance) & (radii <= edges[-1] + tolerance)
    selected = np.clip(radii[inside], edges[0], edges[-1])
    ring = np.minimum(np.searchsorted(edges, selected, side='right') - 1, n - 1)
    local = (selected - edges[ring]) / (edges[ring + 1] - edges[ring])
    counts = np.bincount(ring, minlength=n)
    means = np.divide(np.bincount(ring, weights=local, minlength=n), counts,
                      out=np.full(len(counts), np.nan), where=counts > 0)
    valid = (counts > 0) & (key.carrier_counts > 0) & np.isfinite(key.reference_means)
    diff = means - key.reference_means
    valid &= np.abs(diff) > 1e-14
    result = np.full(len(counts), -1, dtype=int)
    result[valid] = (diff[valid] > 0).astype(int)
    if verbose:
        print(f'[Liu] 復号不能リング: {np.count_nonzero(~valid)}/{len(counts)}')
        print(f'[Liu] 保存範囲外の頂点: {np.count_nonzero(~inside)}/{len(points)}')
    return result
