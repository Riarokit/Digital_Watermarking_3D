"""El Zein et al. の Portion 2 を基にした比較手法。

FCMのmoderateクラスタに属する全キャリアをビットごとのグループに
分割し、各座標へ一律に正負の変位を与える。抽出はグループ内多数決で
行い、キャリアインデックスは埋め込み時のキーから再利用する。
"""

from dataclasses import dataclass, field
import hashlib

import numpy as np
import skfuzzy as fuzz
from scipy.spatial import cKDTree
from sklearn.cluster import KMeans

from DW1_X1_func import (
    ONE_TO_ONE_CANDIDATES,
    ONE_TO_ONE_MODES,
    CORRESPONDENCE_MODES,
    align_attacked_vertices_to_original,
    match_point_cloud_one_to_one,
    repeat_bits_blockwise,
)

@dataclass(frozen=True)
class ElZeinWatermarkKey:
    """埋め込み時のキャリア位置と抽出設定。"""

    mode: str
    watermark_length: int
    scaling_factor: float
    seed: int
    carrier_clusters: tuple
    original_vertex_count: int
    topology_signature: str
    # Lazily computed once per embedding key; reused across attack trials.
    correspondence_cache: dict = field(default_factory=dict, compare=False, repr=False)

    @property
    def carrier_indices(self):
        """Flattened carrier indices retained for reporting compatibility."""
        return tuple(index for cluster in self.carrier_clusters for index in cluster)


def _validate_mesh(vertices, triangles):
    vertices = np.asarray(vertices, dtype=float)
    triangles = np.asarray(triangles, dtype=np.int64)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3).")
    if triangles.ndim != 2 or triangles.shape[1] != 3:
        raise ValueError("triangles must have shape (M, 3).")
    if len(vertices) == 0 or len(triangles) == 0:
        raise ValueError("A non-empty triangle mesh is required.")
    if triangles.min() < 0 or triangles.max() >= len(vertices):
        raise ValueError("triangles contain an invalid vertex index.")
    return vertices, triangles


def reconstruct_elzein_point_mesh(vertices):
    """点群から球転がしで面を再構築し、面番号を元点群の順序に戻す。"""
    vertices = np.asarray(vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError('vertices must contain at least four finite 3D points')
    from DW1_HU_func import _reconstruct_mesh_from_points
    reconstructed, faces = _reconstruct_mesh_from_points(vertices)
    tree = cKDTree(vertices)
    distances, indices = tree.query(reconstructed, k=1)
    tolerance = max(float(np.linalg.norm(np.ptp(vertices, axis=0))), 1.0) * 1e-10
    if np.any(distances > tolerance) or len(np.unique(indices)) != len(indices):
        raise ValueError('再構築頂点を元点群に一意に対応付けられません。重複点等を確認してください。')
    triangles = indices[np.asarray(faces, dtype=np.int64)]
    return triangles


def _validate_bits(watermark_bits):
    raw_bits = np.asarray(watermark_bits).reshape(-1)
    if len(raw_bits) == 0:
        raise ValueError("watermark_bits must contain at least one bit.")
    if np.any((raw_bits != 0) & (raw_bits != 1)):
        raise ValueError("watermark_bits must contain only 0 and 1.")
    return raw_bits.astype(np.uint8)


def _validate_strength(a):
    if not np.isfinite(a) or a <= 0.0:
        raise ValueError("a must be a positive finite scaling factor.")
    return float(a)


def _topology_signature(triangles):
    """Return an order-sensitive signature of triangle connectivity."""
    canonical = np.ascontiguousarray(triangles, dtype="<i8")
    return hashlib.sha256(canonical.tobytes()).hexdigest()


def _mesh_topology(vertices, triangles):
    """頂点ごとの隣接頂点、接続面、単位面法線を返す。"""
    neighbors = [set() for _ in range(len(vertices))]
    incident_faces = [[] for _ in range(len(vertices))]
    face_vectors = np.cross(
        vertices[triangles[:, 1]] - vertices[triangles[:, 0]],
        vertices[triangles[:, 2]] - vertices[triangles[:, 0]],
    )
    lengths = np.linalg.norm(face_vectors, axis=1)
    valid_faces = lengths > 1e-12
    face_normals = np.zeros_like(face_vectors)
    face_normals[valid_faces] = (
        face_vectors[valid_faces] / lengths[valid_faces, None]
    )

    for face_index, (i, j, k) in enumerate(triangles):
        neighbors[i].update((j, k))
        neighbors[j].update((i, k))
        neighbors[k].update((i, j))
        if valid_faces[face_index]:
            incident_faces[i].append(face_index)
            incident_faces[j].append(face_index)
            incident_faces[k].append(face_index)
    return neighbors, incident_faces, face_normals


def local_feature_clustering(vertices, triangles, verbose=False, seed=42):
    """論文Sec. 3.1に従い、moderate形状の次数6頂点を返す。"""
    vertices, triangles = _validate_mesh(vertices, triangles)
    neighbors, incident_faces, face_normals = _mesh_topology(vertices, triangles)

    candidate_indices = []
    features = []
    for vertex_index, faces in enumerate(incident_faces):
        if len(neighbors[vertex_index]) != 6 or len(faces) != 6:
            continue
        normals = face_normals[faces]
        average_normal = normals.mean(axis=0)
        average_length = np.linalg.norm(average_normal)
        if average_length <= 1e-12:
            continue
        average_normal /= average_length
        angles = np.arccos(np.clip(normals @ average_normal, -1.0, 1.0))
        candidate_indices.append(vertex_index)
        features.append(np.sort(angles))

    if len(candidate_indices) < 3:
        raise ValueError(
            "FCM requires at least three valid degree-6 vertices; "
            f"found {len(candidate_indices)}."
        )

    feature_matrix = np.asarray(features, dtype=float)
    centers, memberships, *_ = fuzz.cluster.cmeans(
        feature_matrix.T, c=3, m=2.0, error=1e-5, maxiter=300, seed=seed
    )
    labels = np.argmax(memberships, axis=0)
    roughness = centers.mean(axis=1)
    ordered_clusters = np.argsort(roughness)
    moderate_cluster = ordered_clusters[1]
    selected = np.asarray(candidate_indices, dtype=np.int64)[
        labels == moderate_cluster
    ]
    selected.sort()

    if verbose:
        names = ("low", "moderate", "high")
        print("\n--- El Zein FCM clustering (degree-6 vertices) ---")
        for name, cluster_id in zip(names, ordered_clusters):
            count = int(np.count_nonzero(labels == cluster_id))
            print(
                f"{name:<8}: vertices={count:<6} "
                f"mean angle={roughness[cluster_id]:.6f} rad"
            )
        print("--------------------------------------------------")
    return selected


def spatially_cluster_carriers(
    vertices,
    carrier_indices,
    target_cluster_size=400,
    seed=42,
    verbose=False,
):
    """Partition FCM-selected carriers into spatial KMeans clusters."""
    vertices = np.asarray(vertices, dtype=float)
    carriers = np.asarray(carrier_indices, dtype=np.int64).reshape(-1)
    if target_cluster_size <= 0:
        raise ValueError("target_cluster_size must be positive.")
    if len(carriers) == 0:
        raise ValueError("carrier_indices must not be empty.")
    if np.any(carriers < 0) or np.any(carriers >= len(vertices)):
        raise ValueError("carrier_indices contains an invalid vertex index.")

    cluster_count = len(carriers) // int(target_cluster_size)
    if cluster_count < 1:
        raise ValueError(
            f"target_cluster_size={target_cluster_size} exceeds the "
            f"FCM-selected carrier count {len(carriers)}."
        )
    labels = KMeans(
        n_clusters=cluster_count,
        random_state=seed,
        n_init=10,
    ).fit_predict(vertices[carriers])
    clusters = tuple(
        tuple(int(index) for index in carriers[labels == cluster_id])
        for cluster_id in range(cluster_count)
    )
    if verbose:
        sizes = np.asarray([len(cluster) for cluster in clusters])
        print(
            f"[ElZein] spatial carrier clusters={len(clusters)}, "
            f"size min/mean/max={sizes.min()}/{sizes.mean():.1f}/{sizes.max()}"
        )
    return clusters


def _saved_carrier_clusters(key_info):
    if not isinstance(key_info, ElZeinWatermarkKey):
        raise TypeError("key_info must be returned by the El Zein embedder.")
    if key_info.mode != "elzein":
        raise ValueError(f"Invalid El Zein key mode: {key_info.mode!r}.")
    clusters = tuple(
        np.asarray(cluster, dtype=np.int64)
        for cluster in key_info.carrier_clusters
    )
    if not clusters:
        raise ValueError("The saved carrier-cluster list is empty.")
    return clusters


def embed_watermark_elzein_mesh(
    vertices,
    triangles,
    watermark_bits,
    a,
    verbose=True,
    seed=42,
    carrier_indices=None,
    carrier_clusters=None,
    target_cluster_size=400,
):
    """Portion 2を全moderate頂点へ冗長に埋め込む。

    triangles=None の場合、入力点群から埋込み用メッシュを再構築する。
    点配列の順序と点数は保持する。
    """
    if triangles is None:
        triangles = reconstruct_elzein_point_mesh(vertices)
    vertices, triangles = _validate_mesh(vertices, triangles)
    bits = _validate_bits(watermark_bits)
    a = _validate_strength(a)

    if carrier_clusters is not None and carrier_indices is not None:
        raise ValueError(
            "Specify either carrier_indices or carrier_clusters, not both."
        )
    if carrier_clusters is None:
        if carrier_indices is None:
            carriers = local_feature_clustering(
                vertices, triangles, verbose=verbose, seed=seed
            )
        else:
            carriers = np.asarray(carrier_indices, dtype=np.int64).reshape(-1)
        clusters = spatially_cluster_carriers(
            vertices,
            carriers,
            target_cluster_size=target_cluster_size,
            seed=seed,
            verbose=verbose,
        )
    else:
        clusters = tuple(
            tuple(int(index) for index in cluster)
            for cluster in carrier_clusters
        )

    flattened_carriers = np.asarray(
        [index for cluster in clusters for index in cluster], dtype=np.int64
    )
    if len(flattened_carriers) == 0:
        raise ValueError("carrier_clusters must contain at least one vertex.")
    if np.any(flattened_carriers < 0) or np.any(flattened_carriers >= len(vertices)):
        raise ValueError("carrier_clusters contains an invalid vertex index.")
    if len(np.unique(flattened_carriers)) != len(flattened_carriers):
        raise ValueError("carrier_clusters must be disjoint.")

    usable_clusters = tuple(
        cluster for cluster in clusters if len(cluster) >= len(bits)
    )
    if not usable_clusters:
        raise ValueError(
            f"No spatial carrier cluster contains the {len(bits)} vertices "
            "required to embed one complete watermark."
        )
    if verbose and len(usable_clusters) != len(clusters):
        print(
            f"[ElZein] skipped {len(clusters) - len(usable_clusters)} spatial "
            f"cluster(s) smaller than the {len(bits)}-bit watermark."
        )

    marked = vertices.copy()
    for cluster in usable_clusters:
        cluster = np.asarray(cluster, dtype=np.int64)
        repeat_count = len(cluster) // len(bits)
        repeated_bits = repeat_bits_blockwise(bits, repeat_count, len(cluster))
        signs = 2.0 * np.asarray(repeated_bits, dtype=float) - 1.0
        marked[cluster] += a * signs[:, None]

    key = ElZeinWatermarkKey(
        mode="elzein",
        watermark_length=len(bits),
        scaling_factor=a,
        seed=int(seed),
        carrier_clusters=usable_clusters,
        original_vertex_count=len(vertices),
        topology_signature=_topology_signature(triangles),
    )
    return marked, key


def extract_watermark_elzein_mesh(
    marked_vertices,
    original_vertices,
    triangles,
    key_info,
    verbose=False,
    index_distance_factor=20.0,
    coordinate_distance_factor=2.0,
    max_index_inconsistency_ratio=0.01,
    correspondence_mode="auto",
    one_to_one_candidates=ONE_TO_ONE_CANDIDATES,
    one_to_one_workers=0,
    extraction_mode="mesh",
):
    """対応付けたキャリアの座標差をグループ内多数決して抽出する。

    ``extraction_mode='point_cloud'`` は攻撃後の面情報を必要としない。
    ``hk`` / ``auction`` / ``bidir`` include all original vertices in
    spatially clustered one-to-one matching. Uniqueness is within each
    correspondence cluster, not global. When vertex counts differ or the
    assignment fails, use coordinate-based many-to-one matching.
    """
    if correspondence_mode not in CORRESPONDENCE_MODES:
        raise ValueError(f"correspondence_mode must be one of {CORRESPONDENCE_MODES}.")
    original_vertices = np.asarray(original_vertices, dtype=float)
    if original_vertices.ndim != 2 or original_vertices.shape[1] != 3:
        raise ValueError("original_vertices must have shape (N, 3).")
    if not np.isfinite(original_vertices).all():
        raise ValueError("original_vertices contains NaN or infinity.")
    if extraction_mode == "mesh":
        marked_vertices, triangles = _validate_mesh(marked_vertices, triangles)
    elif extraction_mode == "point_cloud":
        marked_vertices = np.asarray(marked_vertices, dtype=float)
        if marked_vertices.ndim != 2 or marked_vertices.shape[1] != 3 or len(marked_vertices) == 0 or not np.isfinite(marked_vertices).all():
            raise ValueError("marked_vertices must contain finite 3D points")
    else:
        raise ValueError('extraction_mode must be "mesh" or "point_cloud"')
    carrier_clusters = _saved_carrier_clusters(key_info)
    if len(original_vertices) != key_info.original_vertex_count:
        raise ValueError(
            "original_vertices does not match the mesh used for embedding."
        )
    if correspondence_mode in ONE_TO_ONE_MODES and len(marked_vertices) == len(original_vertices):
        # Cache against the actual original geometry, not just its point count.
        # An embedding key is reused across many attack trials in DW2_exp.
        geometry_hash = hashlib.blake2b(
            np.ascontiguousarray(original_vertices).view(np.uint8), digest_size=16
        ).digest()
        if key_info.correspondence_cache.get("geometry_hash") != geometry_hash:
            cluster_count = max(1, len(original_vertices) // 2000)
            labels = KMeans(
                n_clusters=cluster_count, random_state=key_info.seed, n_init=10
            ).fit_predict(original_vertices)
            key_info.correspondence_cache.clear()
            key_info.correspondence_cache.update(geometry_hash=geometry_hash, labels=labels)
        correspondence_labels = key_info.correspondence_cache["labels"]
        try:
            aligned_marked_vertices, matched_vertex_mask, _, _ = match_point_cloud_one_to_one(
                marked_vertices,
                original_vertices,
                correspondence_labels,
                distance_factor=coordinate_distance_factor,
                candidate_counts=one_to_one_candidates,
                workers=one_to_one_workers,
                verbose=verbose,
                mode=correspondence_mode,
            )
        except (RuntimeError, ValueError) as exc:
            if verbose:
                print(
                    f"[ElZein {correspondence_mode}] matching failed; falling back to "
                    f"coordinate many-to-one ({exc})"
                )
            aligned_marked_vertices, matched_vertex_mask = (
                align_attacked_vertices_to_original(
                    marked_vertices,
                    original_vertices,
                    coordinate_distance_factor=coordinate_distance_factor,
                    correspondence_mode="coordinate",
                    verbose=verbose,
                )
            )
    else:
        if correspondence_mode in ONE_TO_ONE_MODES and verbose:
            print(
                f"[ElZein {correspondence_mode}] vertex count changed: "
                f"{len(original_vertices)} -> {len(marked_vertices)}; "
                "correspondence=coordinate fallback"
            )
        effective_mode = (
            "coordinate" if correspondence_mode in ONE_TO_ONE_MODES else correspondence_mode
        )
        aligned_marked_vertices, matched_vertex_mask = (
            align_attacked_vertices_to_original(
                marked_vertices,
                original_vertices,
                index_distance_factor=index_distance_factor,
                coordinate_distance_factor=coordinate_distance_factor,
                max_index_inconsistency_ratio=max_index_inconsistency_ratio,
                correspondence_mode=effective_mode,
                verbose=verbose,
            )
        )

    bit_votes = [[] for _ in range(key_info.watermark_length)]
    for cluster in carrier_clusters:
        # Match the proposed method's complete-cluster rule: one invalid
        # correspondence discards this cluster's complete watermark copy.
        if not np.all(matched_vertex_mask[cluster]):
            continue
        repeat_count = len(cluster) // key_info.watermark_length
        bit_assignment = repeat_bits_blockwise(
            np.arange(key_info.watermark_length),
            repeat_count,
            len(cluster),
        )
        coordinate_sums = (
            aligned_marked_vertices[cluster] - original_vertices[cluster]
        ).sum(axis=1)
        for bit_index, vote in zip(bit_assignment, coordinate_sums > 0):
            bit_votes[int(bit_index)].append(int(vote))

    extracted = []
    for votes in bit_votes:
        ones = votes.count(1)
        zeros = votes.count(0)
        extracted.append(-1 if ones == zeros else int(ones > zeros))
    return extracted


__all__ = [
    "ElZeinWatermarkKey",
    "local_feature_clustering",
    "reconstruct_elzein_point_mesh",
    "spatially_cluster_carriers",
    "embed_watermark_elzein_mesh",
    "extract_watermark_elzein_mesh",
]
