"""El Zein・Hu・Liu・Verma・提案手法の比較実験スクリプト。"""

import contextlib
import io
import os
import sys
import tempfile
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import open3d as o3d

import DW1_ELZ_func as DW1ELZ
import DW1_HU_func as DW1HU
import DW1_LIU_func as DW1LIU
import DW1_VER_func as DW1VER
import DW1_X1_func as DW1X1
import DW2_func as DW2F


# 共通設定
TARGET_PSNR = 60.0
INPUT_FILE = "C:/bun_zipper.ply"
# INPUT_FILE = "C:/dragon.ply"
# INPUT_FILE = "C:/Armadillo.ply"
IMAGE_PATH = "bmp/original/watermark8.bmp"
WATERMARK_SIZE = 8
NUM_EMBEDDING_TRIALS = 5
NUM_ATTACK_TRIALS = 5
EMBEDDING_SEED_BASE = 42
ATTACK_SEED_BASE = 42
VERBOSE_TRIAL_LOGS = False

# 使用可能: "ElZein", "Hu", "Liu", "Verma", "Proposed"
# 例: COMPARED_METHODS = ["ElZein", "Proposed"]
COMPARED_METHODS = [
    # "ElZein",
    # "Hu",
    "Liu",
    # "Verma",
    # "Proposed",
]

EXPERIMENTS = [
    ("noise", [0.6, 0.8, 1.0]),
    ("smoothing", [10, 30, 50]),
    ("cropping", [0.7, 0.5, 0.3]),
    # ("reordering", [0.1, 0.5, 1.0]),
    ("downsampling", [0.8, 1.0, 1.2]),
    # ("visual_quality", [None]),
]

# 攻撃パラメータ
NOISE_MODE = "gaussian"
SMOOTHING_MODE = "mesh"
SMOOTHING_LAMBDA = 0.2
CROPPING_MODE = "axis"
CROPPING_AXIS = 2
DOWNSAMPLING_MODE = "voxel"

# 提案手法
GRAPH_MODE = "knn"
KNN_K = 12
GRAPH_RADIUS = 0.03
# auto / index / coordinate / hk (HK+exact) / auction (HK+auction) / bidir
PROPOSED_CORRESPONDENCE_MODE = "bidir"
PROPOSED_INDEX_DISTANCE_FACTOR = 8.0
PROPOSED_COORDINATE_DISTANCE_FACTOR = 8.0
PROPOSED_MAX_INDEX_INCONSISTENCY_RATIO = 0.01
PROPOSED_ONE_TO_ONE_CANDIDATES = DW1X1.ONE_TO_ONE_CANDIDATES
PROPOSED_ONE_TO_ONE_WORKERS = 0
FLATNESS_WEIGHTING = 0
K_NEIGHBORS = 20
CLUSTER_POINTS_PROPOSED = [500]
BANDS = [
    ("All", 0.0, 1.0, 1.6e-3),
    ("Low", 0.0, 0.2, 3.6e-3),
    ("High", 0.8, 1.0, 3.6e-3),
    # ("DualBand", None, None, None),
]
DUAL_BAND_LOW_RANGE = (0.0, 0.2)
DUAL_BAND_HIGH_RANGE = (0.6, 1.0)
DUAL_BAND_LOW_ENERGY_SHARE = 0.30

# Hu手法
HU_INITIAL_FIDEP = 53.0
HU_T = "auto"   # "auto" or a positive integer
HU_ARNOLD_ITERATIONS = 20
HU_CORRESPONDENCE_MODE = "coordinate"  # auto, index, or coordinate
HU_COORDINATE_DISTANCE_FACTOR = 8.0

# El Zein手法
ELZEIN_EXTRACTION_MODE = "point_cloud"  # point_cloud / mesh
ELZEIN_CORRESPONDENCE_MODE = "bidir"  # auto / index / coordinate / hk / auction / bidir
ELZEIN_INDEX_DISTANCE_FACTOR = 8.0
ELZEIN_COORDINATE_DISTANCE_FACTOR = 8.0
ELZEIN_MAX_INDEX_INCONSISTENCY_RATIO = 0.01
ELZEIN_ONE_TO_ONE_CANDIDATES = DW1X1.ONE_TO_ONE_CANDIDATES
ELZEIN_ONE_TO_ONE_WORKERS = 0
ELZEIN_CLUSTER_POINTS = 100

# Liu手法
LIU_CURVATURE_NEIGHBORS = 24
LIU_EXTRACTION_MODE = "correspondence_center"  # saved / correspondence_center / correspondence_delta
LIU_CORRESPONDENCE_MODE = "bidir"  # auto / index / coordinate / hk / auction / bidir
LIU_COORDINATE_DISTANCE_FACTOR = 8.0
LIU_ONE_TO_ONE_CANDIDATES = DW1X1.ONE_TO_ONE_CANDIDATES
LIU_ONE_TO_ONE_WORKERS = 0

def point_cloud(vertices):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(vertices))
    return pcd


def calculate_target_mse(vertices, target_psnr):
    peak = np.linalg.norm(np.ptp(vertices, axis=0))
    return peak**2 / 10 ** (target_psnr / 10.0)


def embedding_quality(vertices, marked_vertices):
    metrics = DW2F.evaluate_psnr(
        point_cloud(vertices), point_cloud(marked_vertices), by_index=True, verbose=False
    )
    return metrics["mse"], metrics["psnr"]


def apply_attack(vertices, triangles, attack_type, parameter, seed, geometry_mode="mesh"):
    if attack_type == "smoothing":
        if SMOOTHING_MODE not in ("mesh", "point_cloud"):
            raise ValueError('SMOOTHING_MODE must be "mesh" or "point_cloud"')
        if SMOOTHING_MODE == "mesh":
            smoothed = DW2F.mesh_laplacian_smoothing_attack(
                vertices, triangles, lambda_val=SMOOTHING_LAMBDA,
                iterations=int(parameter),
            )
        else:
            smoothed = DW2F.smoothing_attack(
                vertices, lambda_val=SMOOTHING_LAMBDA, iterations=int(parameter)
            )
        # メッシュを要求する旧抽出方式には接続を保持する。
        return smoothed, None if geometry_mode == "point_cloud" else np.asarray(triangles).copy()
    if geometry_mode == "point_cloud":
        attacked = DW2F.apply_point_cloud_attack(
            vertices, attack_type, parameter, seed, noise_mode=NOISE_MODE,
            smoothing_lambda=SMOOTHING_LAMBDA, cropping_mode=CROPPING_MODE,
            cropping_axis=CROPPING_AXIS, downsampling_mode=DOWNSAMPLING_MODE,
        )
        return attacked, None
    if attack_type == "visual_quality":
        return np.asarray(vertices).copy(), np.asarray(triangles).copy()
    return DW2F.apply_mesh_attack(
        vertices,
        triangles,
        attack_type,
        parameter,
        seed,
        noise_mode=NOISE_MODE,
        smoothing_lambda=SMOOTHING_LAMBDA,
        cropping_mode=CROPPING_MODE,
        cropping_axis=CROPPING_AXIS,
        downsampling_mode=DOWNSAMPLING_MODE,
    )


def run_trial_call(function, *args, **kwargs):
    """試行内の通常ログを抑えつつ、例外は呼び出し元へ伝える。"""
    if VERBOSE_TRIAL_LOGS:
        return function(*args, **kwargs)
    with contextlib.redirect_stdout(io.StringIO()):
        return function(*args, **kwargs)


def match_strength(
    original,
    embed_function,
    target_mse,
    initial_strength,
    label,
    return_strength=False,
):
    """変位と強度の比例関係から、目標MSEに対応する強度を求める。"""
    original = np.asarray(original, dtype=np.float64)
    initial_candidate = np.asarray(
        embed_function(initial_strength), dtype=np.float64
    )
    initial_displacement = initial_candidate - original
    mse, _ = embedding_quality(original, initial_candidate)
    if mse <= 0.0 or not np.isfinite(mse):
        raise RuntimeError(f"{label}: initial embedding produced invalid MSE={mse}.")

    strength = initial_strength * np.sqrt(target_mse / mse)
    candidate = original + initial_displacement * (strength / initial_strength)
    mse, psnr = embedding_quality(original, candidate)

    # 再埋め込みせず、比例変位のスケーリングだけを一度補正する。
    if mse > 0.0 and abs(mse - target_mse) / target_mse >= 3e-4:
        strength *= np.sqrt(target_mse / mse)
        candidate = original + initial_displacement * (
            strength / initial_strength
        )
        mse, psnr = embedding_quality(original, candidate)

    print(f"[{label}] strength={strength:.6e}, PSNR={psnr:.2f} dB")
    if return_strength:
        return candidate, strength
    return candidate


def match_linear_displacement(original, unit_displacement, target_mse, label):
    """事前計算したbeta=1の変位を、目標MSEに合う強度へ直接拡大・縮小する。"""
    original = np.asarray(original, dtype=np.float64)
    unit_displacement = np.asarray(unit_displacement, dtype=np.float64)
    if original.shape != unit_displacement.shape:
        raise ValueError(f"{label}: 変位と頂点座標の形状が一致しません。")

    unit_mse = float(np.mean(np.sum(unit_displacement**2, axis=1)))
    if unit_mse <= 0.0 or not np.isfinite(unit_mse):
        raise RuntimeError(
            f"{label}: 事前計算した埋め込み変位の単位MSEが不正です: "
            f"{unit_mse}"
        )

    strength = float(np.sqrt(target_mse / unit_mse))
    candidate = original + strength * unit_displacement
    mse, psnr = embedding_quality(original, candidate)

    # 浮動小数点の丸め誤差が現れた場合は、軽量な強度調整だけを再実行する。
    if mse > 0.0 and abs(mse - target_mse) / target_mse >= 3e-4:
        strength *= float(np.sqrt(target_mse / mse))
        candidate = original + strength * unit_displacement
        mse, psnr = embedding_quality(original, candidate)

    print(f"[{label}] strength={strength:.6e}, PSNR={psnr:.2f} dB")
    return candidate, strength


def match_hu_fidep(vertices, triangles, bits, target_mse):
    """Hu法のFidePを調整し、埋め込み後の実測MSEを目標値に合わせる。"""

    def embed(fidep):
        return DW1HU.embed_watermark_hu_mesh(
            vertices,
            triangles,
            bits,
            FideP=fidep,
            T=HU_T,
            watermark_size=WATERMARK_SIZE,
            arnold_iterations=HU_ARNOLD_ITERATIONS,
        )

    marked, key, alpha = embed(HU_INITIAL_FIDEP)
    mse, _ = embedding_quality(vertices, marked)
    if mse <= 0.0:
        raise RuntimeError("Hu: initial embedding produced zero MSE.")

    # alpha is proportional to 10**(-FideP/20), while MSE is proportional
    # to alpha**2. Therefore the target FideP can be calculated directly.
    fidep = HU_INITIAL_FIDEP - 10.0 * np.log10(target_mse / mse)
    marked, key, alpha = embed(fidep)
    mse, psnr = embedding_quality(vertices, marked)

    # Correct once if reconstruction introduced a measurable numerical error.
    if abs(mse - target_mse) / target_mse >= 3e-4 and mse > 0.0:
        fidep -= 10.0 * np.log10(target_mse / mse)
        marked, key, alpha = embed(fidep)
        mse, psnr = embedding_quality(vertices, marked)

    requested_t = f"{HU_T} -> " if HU_T == "auto" else ""
    print(
        f"[Hu] T={requested_t}{key.circular_count}, FideP={fidep:.6f}, "
        f"alpha={alpha:.6e}, PSNR={psnr:.2f} dB"
    )
    return marked, key, alpha


def embed_proposed(vertices, labels, bits, min_spectrum, max_spectrum, beta):
    return DW1X1.embed_watermark_x1(
        vertices,
        labels,
        bits,
        beta=beta,
        graph_mode=GRAPH_MODE,
        k=KNN_K,
        radius=GRAPH_RADIUS,
        flatness_weighting=FLATNESS_WEIGHTING,
        k_neighbors=K_NEIGHBORS,
        min_spectre=min_spectrum,
        max_spectre=max_spectrum,
    )


def visual_quality_scores(original, marked):
    """PC-MSDMは低いほど、それ以外の指標は高いほど高品質となる。"""
    before = point_cloud(original)
    after = point_cloud(marked)
    return {
        "PC-MSDM": DW2F.evaluate_pc_msdm(before, after, verbose=False),
        "AngularSimilarity": DW2F.evaluate_angular_similarity(
            before, after, verbose=False
        ),
        "P2D": DW2F.evaluate_p2d(before, after, verbose=False),
        "PointSSIM": DW2F.evaluate_point_ssim(before, after, verbose=False),
    }


def bit_error_rate(reference_bits, extracted_bits):
    _, ber = DW2F.evaluate_robustness(
        reference_bits, extracted_bits, verbose=False
    )
    return ber


def load_mesh():
    if not os.path.isfile(INPUT_FILE):
        raise FileNotFoundError(f"Input mesh not found: {INPUT_FILE}")
    mesh_smoothing = (SMOOTHING_MODE == "mesh"
                      and any(kind == "smoothing" for kind, _ in EXPERIMENTS))
    point_only = (ELZEIN_EXTRACTION_MODE == "point_cloud"
                  and not mesh_smoothing
                  and not (set(COMPARED_METHODS) & {"Hu", "Verma"}))
    if point_only:
        cloud = o3d.io.read_point_cloud(INPUT_FILE)
        if len(cloud.points) == 0:
            raise ValueError("The input point cloud is empty.")
        pcd = DW2F.normalize_point_cloud(cloud)
        return np.asarray(pcd.points).copy(), np.empty((0, 3), dtype=np.int64)
    mesh = o3d.io.read_triangle_mesh(INPUT_FILE)
    if len(mesh.vertices) == 0 or len(mesh.triangles) == 0:
        raise ValueError("この設定には三角形面を含む入力メッシュが必要です。SMOOTHING_MODE='mesh' は元メッシュの辺を使います。")

    vertices = np.asarray(mesh.vertices).copy()
    triangles = np.asarray(mesh.triangles).copy()
    vertices, triangles, _ = DW2F.remove_unreferenced_vertices(vertices, triangles)
    pcd = DW2F.normalize_point_cloud(point_cloud(vertices))
    return np.asarray(pcd.points).copy(), triangles


def prepare_methods(
    vertices,
    triangles,
    bits,
    target_mse,
    embedding_seed,
    deterministic_cache,
    spectral_cache_root=None,
):
    """各方式を一度埋め込み、方式名・頂点・抽出関数をまとめる。"""
    methods = {}
    newly_prepared = []
    available = {"ElZein", "Hu", "Liu", "Verma", "Proposed"}
    selected_methods = set(COMPARED_METHODS)
    unknown = selected_methods - available
    if unknown:
        raise ValueError(
            f"Unknown method(s): {sorted(unknown)}. "
            f"Available methods: {sorted(available)}"
        )
    if not selected_methods:
        raise ValueError("COMPARED_METHODS must contain at least one method.")

    if "ElZein" in selected_methods:
        print("\n[ElZein] redundant Portion 2 embedding...")
        if ELZEIN_EXTRACTION_MODE not in ("mesh", "point_cloud"):
            raise ValueError('ELZEIN_EXTRACTION_MODE must be "mesh" or "point_cloud"')
        if ELZEIN_EXTRACTION_MODE == "point_cloud":
            if "ElZein_reconstructed_triangles" not in deterministic_cache:
                print("[ElZein] reconstructing embedding mesh from point cloud...")
                deterministic_cache["ElZein_reconstructed_triangles"] = (
                    DW1ELZ.reconstruct_elzein_point_mesh(vertices)
                )
            elzein_triangles = deterministic_cache["ElZein_reconstructed_triangles"]
        else:
            elzein_triangles = triangles
        elzein_selected = DW1ELZ.local_feature_clustering(
            vertices, elzein_triangles, seed=embedding_seed, verbose=False
        )
        elzein_clusters = DW1ELZ.spatially_cluster_carriers(
            vertices,
            elzein_selected,
            target_cluster_size=ELZEIN_CLUSTER_POINTS,
            seed=embedding_seed,
            verbose=False,
        )
        _, elzein_strength = match_strength(
            vertices,
            lambda a: DW1ELZ.embed_watermark_elzein_mesh(
                vertices,
                elzein_triangles,
                bits,
                a=a,
                verbose=False,
                seed=embedding_seed,
                carrier_clusters=elzein_clusters,
            )[0],
            target_mse,
            1e-3,
            "ElZein",
            return_strength=True,
        )
        marked, elzein_key = DW1ELZ.embed_watermark_elzein_mesh(
            vertices,
            elzein_triangles,
            bits,
            a=elzein_strength,
            verbose=False,
            seed=embedding_seed,
            carrier_clusters=elzein_clusters,
        )
        methods["ElZein"] = {
            "vertices": marked,
            "triangles": triangles,
            "geometry_mode": ELZEIN_EXTRACTION_MODE,
            "extract": lambda attacked, attacked_triangles: (
                DW1ELZ.extract_watermark_elzein_mesh(
                    attacked,
                    vertices,
                    attacked_triangles,
                    key_info=elzein_key,
                    verbose=False,
                    index_distance_factor=ELZEIN_INDEX_DISTANCE_FACTOR,
                    coordinate_distance_factor=(
                        ELZEIN_COORDINATE_DISTANCE_FACTOR
                    ),
                    max_index_inconsistency_ratio=(
                        ELZEIN_MAX_INDEX_INCONSISTENCY_RATIO
                    ),
                    correspondence_mode=ELZEIN_CORRESPONDENCE_MODE,
                    one_to_one_candidates=ELZEIN_ONE_TO_ONE_CANDIDATES,
                    one_to_one_workers=ELZEIN_ONE_TO_ONE_WORKERS,
                    extraction_mode=ELZEIN_EXTRACTION_MODE,
                )
            ),
        }
        newly_prepared.append("ElZein")

    if "Hu" in selected_methods:
        if "Hu" in deterministic_cache:
            methods["Hu"] = deterministic_cache["Hu"]
        else:
            print("\n[Hu] surface EMD embedding...")
            hu_marked, hu_key, _ = match_hu_fidep(
                vertices, triangles, bits, target_mse
            )
            methods["Hu"] = {
                "vertices": hu_marked,
                "triangles": triangles,
                "circular_count": hu_key.circular_count,
                "extract": lambda attacked, attacked_triangles: (
                    DW1HU.extract_watermark_hu_mesh(
                        attacked,
                        attacked_triangles,
                        hu_key,
                        correspondence_mode=HU_CORRESPONDENCE_MODE,
                        coordinate_distance_factor=(
                            HU_COORDINATE_DISTANCE_FACTOR
                        ),
                        verbose=VERBOSE_TRIAL_LOGS,
                    )
                ),
            }
            deterministic_cache["Hu"] = methods["Hu"]
            newly_prepared.append("Hu")

    if "Liu" in selected_methods:
        if "Liu" in deterministic_cache:
            methods["Liu"] = deterministic_cache["Liu"]
        else:
            print("\n[Liu] ring distribution embedding...")
            peak = float(np.linalg.norm(np.ptp(vertices, axis=0)))
            target_psnr = 10.0 * np.log10(peak**2 / target_mse)
            try:
                liu_marked, liu_key = DW1LIU.embed_watermark_liu(
                    vertices, bits, target_psnr=target_psnr,
                    neighbors=LIU_CURVATURE_NEIGHBORS,
                )
            except ValueError as error:
                raise ValueError(
                    f"Liu: {len(bits)} bit / PSNR {target_psnr:.2f} dB の埋込みに失敗しました。"
                    " リング内の移動で目標PSNRに到達できない場合は、"
                    "透かしサイズまたは全手法共通のTARGET_PSNRを見直してください。"
                    f" 詳細: {error}"
                ) from error
            print(
                f"[Liu] extraction={LIU_EXTRACTION_MODE}, "
                f"correspondence={LIU_CORRESPONDENCE_MODE}, "
                f"empty carrier rings={np.count_nonzero(liu_key.carrier_counts == 0)}/{len(bits)}, "
                f"PSNR={liu_key.psnr:.2f} dB"
            )
            methods["Liu"] = {
                "vertices": liu_marked,
                "triangles": triangles,
                "extraction_mode": LIU_EXTRACTION_MODE,
                "extract": lambda attacked, _attacked_triangles: (
                    DW1LIU.extract_watermark_liu(
                        attacked, liu_key, verbose=VERBOSE_TRIAL_LOGS,
                        extraction_mode=LIU_EXTRACTION_MODE,
                        original_points=vertices,
                        correspondence_mode=LIU_CORRESPONDENCE_MODE,
                        coordinate_distance_factor=LIU_COORDINATE_DISTANCE_FACTOR,
                        one_to_one_candidates=LIU_ONE_TO_ONE_CANDIDATES,
                        one_to_one_workers=LIU_ONE_TO_ONE_WORKERS,
                    )
                ),
            }
            deterministic_cache["Liu"] = methods["Liu"]
            newly_prepared.append("Liu")

    if "Verma" in selected_methods:
        if "Verma" in deterministic_cache:
            methods["Verma"] = deterministic_cache["Verma"]
        else:
            print("\n[Verma] virtual histogram embedding...")
            verma_marked, verma_key, _ = DW1VER.embed_watermark_verma_mesh(
                vertices, triangles, bits
            )
            methods["Verma"] = {
                "vertices": verma_marked,
                "triangles": triangles,
                "extract": (
                    lambda attacked, _attacked_triangles: (
                        [-1] * len(bits)
                        if np.asarray(attacked).shape != vertices.shape
                        else DW1VER.extract_watermark_verma_mesh(
                            vertices, attacked, triangles, key_info=verma_key
                        )
                    )
                ),
            }
            deterministic_cache["Verma"] = methods["Verma"]
            newly_prepared.append("Verma")

    if "Proposed" in selected_methods:
        for cluster_points in CLUSTER_POINTS_PROPOSED:
            spectral_cache_dir = (
                None
                if spectral_cache_root is None
                else Path(spectral_cache_root) / f"clusters_{cluster_points}"
            )
            print(
                f"\n[Proposed] KMeans: approximately "
                f"{cluster_points} points/cluster..."
            )
            labels = DW1X1.kmeans_cluster_points(
                vertices, cluster_point=cluster_points, seed=embedding_seed
            )
            min_size = min(
                np.count_nonzero(labels == label) for label in np.unique(labels)
            )
            if min_size < len(bits):
                print(
                    f"[Warning] smallest cluster={min_size}, "
                    f"watermark bits={len(bits)}."
                )
            print(
                "[Proposed] 各クラスタを一度だけ固有値分解し、"
                "全周波数帯の変位を一括計算します..."
            )
            single_band_specs = [
                (band, min_spectrum, max_spectrum)
                for band, min_spectrum, max_spectrum, _ in BANDS
                if band != "DualBand"
            ]
            band_displacements = DW1X1.prepare_watermark_x1_band_displacements(
                vertices,
                labels,
                bits,
                single_band_specs,
                graph_mode=GRAPH_MODE,
                k=KNN_K,
                radius=GRAPH_RADIUS,
                flatness_weighting=FLATNESS_WEIGHTING,
                k_neighbors=K_NEIGHBORS,
                spectral_cache_dir=spectral_cache_dir,
            )
            for band, min_spectrum, max_spectrum, _initial_beta in BANDS:
                name = f"P-{band}({cluster_points})"
                if band == "DualBand":
                    dualband_displacement = (
                        DW1X1.prepare_watermark_x1_dualband_displacement(
                            vertices,
                            labels,
                            bits,
                            graph_mode=GRAPH_MODE,
                            k=KNN_K,
                            radius=GRAPH_RADIUS,
                            flatness_weighting=FLATNESS_WEIGHTING,
                            k_neighbors=K_NEIGHBORS,
                            low_band=DUAL_BAND_LOW_RANGE,
                            high_band=DUAL_BAND_HIGH_RANGE,
                            low_energy_share=DUAL_BAND_LOW_ENERGY_SHARE,
                        )
                    )
                    marked, embedding_strength = match_linear_displacement(
                        vertices,
                        dualband_displacement,
                        target_mse,
                        name,
                    )
                    # This fixed alternating reference is payload-independent.
                    # It gives the geometry-only gate the expected normal
                    # variation of a marked cloud without spending payload or
                    # distortion energy on a pilot.
                    virtual_bits = (
                        np.arange(len(bits), dtype=np.int64) % 2
                    ).astype(np.uint8)
                    virtual_displacement = (
                        DW1X1.prepare_watermark_x1_dualband_displacement(
                            vertices,
                            labels,
                            virtual_bits,
                            graph_mode=GRAPH_MODE,
                            k=KNN_K,
                            radius=GRAPH_RADIUS,
                            flatness_weighting=FLATNESS_WEIGHTING,
                            k_neighbors=K_NEIGHBORS,
                            low_band=DUAL_BAND_LOW_RANGE,
                            high_band=DUAL_BAND_HIGH_RANGE,
                            low_energy_share=DUAL_BAND_LOW_ENERGY_SHARE,
                        )
                    )
                    virtual_marked = (
                        vertices + embedding_strength * virtual_displacement
                    )
                    attack_reference_feature = DW1X1.dualband_geometry_feature(
                        virtual_marked
                    )
                    methods[name] = {
                        "vertices": marked,
                        "triangles": triangles,
                        "extract": (
                            lambda attacked, _attacked_triangles, lab=labels,
                            feature=attack_reference_feature: (
                                DW1X1.extract_watermark_x1_dualband(
                                    attacked,
                                    vertices,
                                    lab,
                                    len(bits),
                                    graph_mode=GRAPH_MODE,
                                    k=KNN_K,
                                    radius=GRAPH_RADIUS,
                                    index_distance_factor=(
                                        PROPOSED_INDEX_DISTANCE_FACTOR
                                    ),
                                    coordinate_distance_factor=(
                                        PROPOSED_COORDINATE_DISTANCE_FACTOR
                                    ),
                                    max_index_inconsistency_ratio=(
                                        PROPOSED_MAX_INDEX_INCONSISTENCY_RATIO
                                    ),
                                    correspondence_mode=(
                                        PROPOSED_CORRESPONDENCE_MODE
                                    ),
                                    one_to_one_candidates=(
                                        PROPOSED_ONE_TO_ONE_CANDIDATES
                                    ),
                                    one_to_one_workers=(
                                        PROPOSED_ONE_TO_ONE_WORKERS
                                    ),
                                    low_band=DUAL_BAND_LOW_RANGE,
                                    high_band=DUAL_BAND_HIGH_RANGE,
                                    attack_reference_feature=feature,
                                )
                            )
                        ),
                    }
                    newly_prepared.append(name)
                    continue
                marked, _ = match_linear_displacement(
                    vertices,
                    band_displacements[band],
                    target_mse,
                    name,
                )
                methods[name] = {
                    "vertices": marked,
                    "triangles": triangles,
                    "extract": (
                        lambda attacked, _attacked_triangles, lab=labels,
                        lo=min_spectrum, hi=max_spectrum,
                        cache=spectral_cache_dir: (
                            DW1X1.extract_watermark_x1(
                                attacked,
                                vertices,
                                lab,
                                len(bits),
                                graph_mode=GRAPH_MODE,
                                k=KNN_K,
                                radius=GRAPH_RADIUS,
                                min_spectre=lo,
                                max_spectre=hi,
                                index_distance_factor=(
                                    PROPOSED_INDEX_DISTANCE_FACTOR
                                ),
                                coordinate_distance_factor=(
                                    PROPOSED_COORDINATE_DISTANCE_FACTOR
                                ),
                                max_index_inconsistency_ratio=(
                                    PROPOSED_MAX_INDEX_INCONSISTENCY_RATIO
                                ),
                                correspondence_mode=(
                                    PROPOSED_CORRESPONDENCE_MODE
                                ),
                                one_to_one_candidates=(
                                    PROPOSED_ONE_TO_ONE_CANDIDATES
                                ),
                                one_to_one_workers=(
                                    PROPOSED_ONE_TO_ONE_WORKERS
                                ),
                                spectral_cache_dir=cache,
                            )
                        )
                    ),
                }
                newly_prepared.append(name)

    print(f"\nEmbedding quality (seed={embedding_seed}, before attacks):")
    for name, method in methods.items():
        if name == "Liu" or name.startswith("P-"):
            method["geometry_mode"] = "point_cloud"
    for name in newly_prepared:
        method = methods[name]
        _, psnr = embedding_quality(vertices, method["vertices"])
        method["psnr"] = psnr
        print(f"  {name:<20} PSNR={psnr:.2f} dB")
        if name == "Verma":
            print(f"    (fixed strength: TARGET_PSNR is ignored for {name})")
        elif not np.isfinite(psnr) or abs(psnr - TARGET_PSNR) > 0.05:
            raise RuntimeError(
                f"{name}: embedding PSNR is {psnr:.4f} dB; "
                f"expected {TARGET_PSNR:.4f} +/- 0.05 dB."
            )
    return methods, newly_prepared


def attack_trial_count(attack_type):
    """乱数を使う攻撃のみ複数回試行し、決定論的攻撃の重複実行を避ける。"""
    if NUM_ATTACK_TRIALS < 1:
        raise ValueError("NUM_ATTACK_TRIALS must be at least 1.")
    if attack_type in {"noise", "reordering"}:
        return NUM_ATTACK_TRIALS
    if attack_type == "downsampling" and DOWNSAMPLING_MODE in {"random", "fps"}:
        return NUM_ATTACK_TRIALS
    return 1


def run_robustness_experiment(method_variants, bits, attack_type, parameters):
    results = {name: [] for name in method_variants}
    trial_count = attack_trial_count(attack_type)
    for parameter in parameters:
        print(f"  {attack_type}={parameter}: {trial_count} attack trial(s)")
        for name, variants in method_variants.items():
            ber_values = []
            for variant_index, method in enumerate(variants):
                for attack_trial in range(trial_count):
                    seed = ATTACK_SEED_BASE + attack_trial
                    try:
                        attacked, attacked_triangles = run_trial_call(
                            apply_attack,
                            method["vertices"],
                            method["triangles"],
                            attack_type,
                            parameter,
                            seed,
                            method.get("geometry_mode", "mesh"),
                        )
                        extracted = run_trial_call(
                            method["extract"], attacked, attacked_triangles
                        )
                        ber_values.append(bit_error_rate(bits, extracted))
                    except Exception as error:
                        raise RuntimeError(
                            f"{name}: {attack_type}={parameter}, "
                            f"embedding trial={variant_index + 1}, "
                            f"attack trial={attack_trial + 1} failed."
                        ) from error
            results[name].append(float(np.mean(ber_values)))
    return results


def run_visual_quality_experiment(method_variants, original):
    results = {}
    for name, variants in method_variants.items():
        scores = [
            visual_quality_scores(original, method["vertices"])
            for method in variants
        ]
        results[name] = {
            metric: float(np.mean([score[metric] for score in scores]))
            for metric in scores[0]
        }
    return results


def result_method_label(name, method_variants):
    """固定強度方式の結果ラベルに実測PSNRを付ける。"""
    if name == "Verma":
        return f"{name} ({method_variants[name][0]['psnr']:.2f} dB)"
    if name == "Hu":
        return f"Hu (T={method_variants[name][0]['circular_count']})"
    if name == "Liu":
        return f"Liu ({method_variants[name][0]['extraction_mode']})"
    return name


def embedding_variant_label(name, method_variants):
    """Describe a method's embedding variants, including resolved Hu T."""
    label = f"{name}={len(method_variants[name])}"
    if name == "Hu":
        label += f" (T={method_variants[name][0]['circular_count']})"
    return label


def print_robustness_table(
    attack_type, parameters, results, method_variants
):
    names = list(results)
    method_labels = [
        result_method_label(name, method_variants) for name in names
    ]
    parameter_labels = [str(parameter) for parameter in parameters]
    method_width = max(20, *(len(label) for label in method_labels))
    value_width = max(12, *(len(label) for label in parameter_labels))
    attack_details = f"attack trials={attack_trial_count(attack_type)}"
    if attack_type == "smoothing":
        attack_details += f", mode={SMOOTHING_MODE}, lambda={SMOOTHING_LAMBDA}"
    print(f"\nRobustness: {attack_type}, BER, {attack_details}")
    print(
        "Embedding variants: "
        + ", ".join(
            embedding_variant_label(name, method_variants) for name in names
        )
    )
    header = [f"{'Method':<{method_width}}"]
    header.extend(f"{label:>{value_width}}" for label in parameter_labels)
    print(" | ".join(header))
    print("-" * (method_width + (value_width + 3) * len(parameters)))
    for name, method_label in zip(names, method_labels):
        row = [f"{method_label:<{method_width}}"]
        row.extend(f"{value:>{value_width}.4f}" for value in results[name])
        print(" | ".join(row))


def print_visual_quality_table(results, method_variants):
    metrics = ("PC-MSDM", "AngularSimilarity", "P2D", "PointSSIM")
    metric_labels = (
        "PC-MSDM (lower)",
        "AngularSimilarity (higher)",
        "P2D (higher)",
        "PointSSIM (higher)",
    )
    print("\nVisual quality without attack")
    print(
        " | ".join(
            f"{value:<26}" for value in ("Method", *metric_labels)
        )
    )
    print("-" * (29 * (len(metric_labels) + 1)))
    for name, scores in results.items():
        values = [
            result_method_label(name, method_variants),
            *(f"{scores[metric]:.4f}" for metric in metrics),
        ]
        print(" | ".join(f"{value:<26}" for value in values))


def prepare_method_variants(vertices, triangles, bits, target_mse):
    """乱数依存方式はseedごとに再埋め込みし、決定論的方式は再利用する。"""
    if NUM_EMBEDDING_TRIALS < 1:
        raise ValueError("NUM_EMBEDDING_TRIALS must be at least 1.")
    deterministic_cache = {}
    method_variants = {}
    for trial in range(NUM_EMBEDDING_TRIALS):
        embedding_seed = EMBEDDING_SEED_BASE + trial
        print(
            f"\n========== Embedding trial {trial + 1} / "
            f"{NUM_EMBEDDING_TRIALS} (seed={embedding_seed}) =========="
        )
        np.random.seed(embedding_seed)
        methods, newly_prepared = prepare_methods(
            vertices,
            triangles,
            bits,
            target_mse,
            embedding_seed,
            deterministic_cache,
        )
        for name in newly_prepared:
            method_variants.setdefault(name, []).append(methods[name])

    if not method_variants:
        raise RuntimeError("No method variants were prepared.")
    return method_variants


def main():
    np.random.seed(EMBEDDING_SEED_BASE)
    vertices, triangles = load_mesh()
    if not os.path.isfile(IMAGE_PATH):
        raise FileNotFoundError(f"Watermark image not found: {IMAGE_PATH}")
    bits = DW2F.image_to_bitarray(IMAGE_PATH, n=WATERMARK_SIZE)

    target_mse = calculate_target_mse(vertices, TARGET_PSNR)
    geometry = (f"Mesh: {len(vertices)} vertices, {len(triangles)} faces"
                if len(triangles) else f"Point cloud: {len(vertices)} points")
    print(f"{geometry}; watermark={len(bits)} bits; target PSNR={TARGET_PSNR} dB")
    print(f"[ElZein] extraction_mode={ELZEIN_EXTRACTION_MODE}; "
          f"smoothing_mode={SMOOTHING_MODE}; other attacks depend on method geometry")
    if NUM_EMBEDDING_TRIALS < 1:
        raise ValueError("NUM_EMBEDDING_TRIALS must be at least 1.")

    cache_parent = Path(__file__).resolve().parent / "tmp"
    cache_parent.mkdir(parents=True, exist_ok=True)
    deterministic_cache = {}
    method_summaries = {}
    robustness_samples = {
        index: {} for index, (kind, _) in enumerate(EXPERIMENTS)
        if kind != "visual_quality"
    }
    visual_samples = {
        index: {} for index, (kind, _) in enumerate(EXPERIMENTS)
        if kind == "visual_quality"
    }

    for trial in range(NUM_EMBEDDING_TRIALS):
        embedding_seed = EMBEDDING_SEED_BASE + trial
        print(
            f"\n========== Embedding trial {trial + 1} / "
            f"{NUM_EMBEDDING_TRIALS} (seed={embedding_seed}) =========="
        )
        np.random.seed(embedding_seed)
        with tempfile.TemporaryDirectory(
            prefix=f"dw2_gft_seed_{embedding_seed}_", dir=cache_parent
        ) as spectral_cache_root:
            print(f"[GFT cache] temporary directory: {spectral_cache_root}")
            methods, newly_prepared = prepare_methods(
                vertices,
                triangles,
                bits,
                target_mse,
                embedding_seed,
                deterministic_cache,
                spectral_cache_root=spectral_cache_root,
            )
            active_variants = {
                name: [methods[name]] for name in newly_prepared
            }
            for name in newly_prepared:
                summary = {"psnr": methods[name]["psnr"]}
                if name == "Hu":
                    summary["circular_count"] = methods[name]["circular_count"]
                if name == "Liu":
                    summary["extraction_mode"] = methods[name]["extraction_mode"]
                method_summaries.setdefault(name, []).append(summary)

            for experiment_index, (experiment_type, parameters) in enumerate(
                EXPERIMENTS
            ):
                if experiment_type == "visual_quality":
                    scores = run_visual_quality_experiment(
                        active_variants, vertices
                    )
                    for name, values in scores.items():
                        visual_samples[experiment_index].setdefault(
                            name, []
                        ).append(values)
                else:
                    results = run_robustness_experiment(
                        active_variants, bits, experiment_type, parameters
                    )
                    for name, values in results.items():
                        per_parameter = robustness_samples[
                            experiment_index
                        ].setdefault(
                            name, [[] for _ in parameters]
                        )
                        for parameter_index, value in enumerate(values):
                            per_parameter[parameter_index].append(value)
            print(f"[GFT cache] deleting temporary cache for seed={embedding_seed}")

    for experiment_index, (experiment_type, parameters) in enumerate(EXPERIMENTS):
        if experiment_type == "visual_quality":
            averaged = {
                name: {
                    metric: float(np.mean([sample[metric] for sample in samples]))
                    for metric in samples[0]
                }
                for name, samples in visual_samples[experiment_index].items()
            }
            print_visual_quality_table(averaged, method_summaries)
        else:
            averaged = {
                name: [float(np.mean(samples)) for samples in per_parameter]
                for name, per_parameter in robustness_samples[
                    experiment_index
                ].items()
            }
            print_robustness_table(
                experiment_type, parameters, averaged, method_summaries
            )


class _TeeStream:
    """画面とログへ同じ出力を書き込み、途中経過も即時保存する。"""

    def __init__(self, console, log):
        self.console = console
        self.log = log

    def write(self, text):
        self.console.write(text)
        self.log.write(text)
        self.log.flush()
        return len(text)

    def flush(self):
        self.console.flush()
        self.log.flush()


def run_with_logging():
    log_dir = Path(__file__).resolve().parent / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    log_path = log_dir / f"DW2_exp_{timestamp}.log"
    with log_path.open("x", encoding="utf-8") as log:
        with contextlib.redirect_stdout(_TeeStream(sys.stdout, log)), \
                contextlib.redirect_stderr(_TeeStream(sys.stderr, log)):
            print(f"Log: {log_path}")
            print(f"Started: {datetime.now().isoformat(timespec='seconds')}")
            print(f"Input: {INPUT_FILE}")
            print(f"Experiments: {EXPERIMENTS}")
            try:
                main()
            except BaseException:
                traceback.print_exc()
                raise
            finally:
                print(f"Ended: {datetime.now().isoformat(timespec='seconds')}")


if __name__ == "__main__":
    run_with_logging()
