import time

import numpy as np
import open3d as o3d

import DW1_ELZ_func as DW1ELZ
import DW1_X1_func as DW1X1
import DW2_func as DW2F


if __name__ == "__main__":
    """El Zein Portion 2ベースの冗長埋め込み方式を実行・評価する。

    パラメータ詳細:
      extraction_mode
          "point_cloud": 点群から埋込用メッシュを再構築し、点群攻撃・抽出。
          "mesh": 入力メッシュを用いる従来の攻撃・抽出。
      correspondence_mode
          "auto", "index", "coordinate", "hk" (HK+厳密割当),
          "auction" (HK+auction割当), "bidir" (双方向候補+厳密割当)。
      one_to_one_candidates / one_to_one_workers
          hk/auction の候補数列 / 0=自動（大規模時は最大8）、正数=ワーカ数。

      attack_type / attack_parameter
          "none"（未使用）、"noise"（率%）、"smoothing"（反復回数）、
          "cropping"（保持率 0–1）、"downsampling"（voxelサイズ%）、
          "reordering"（並べ替え率 0–1）。attack_seed は乱数シード。
    """

    # === 埋込設定 ===
    image_path = "bmp/original/watermark16.bmp"
    n = 16
    # === 対応付け設定 ===
    extraction_mode = "point_cloud"  # point_cloud / mesh
    correspondence_mode = "bidir"
    coordinate_distance_factor = 8.0
    one_to_one_candidates = DW1X1.ONE_TO_ONE_CANDIDATES
    one_to_one_workers = 0
    # === 攻撃設定 ===
    attack_type = "none"
    attack_parameter = 0.3
    attack_seed = 42
    noise_mode = "gaussian"
    smoothing_mode = "mesh"
    smoothing_lambda = 0.1
    cropping_mode = "axis"
    cropping_axis = 2
    downsampling_mode = "voxel"

    # === 可視化設定 ===
    show = True
    QUALITATIVE_VIEW_AZIMUTH = 0
    # === メッシュ別埋込プリセット ===
    # a = 2.53e-3  # Bunny用
    a = 4.6e-3  # Dragon用
    # a = 3.21e-3  # Armadillo用

    # 1. データ取得
    # input_file = "C:/bun_zipper.ply"
    # input_file = "C:/dragon.ply"
    input_file = "C:/Armadillo.ply"
    # 2. 前処理
    attack_triangles = None
    if extraction_mode == "point_cloud" and attack_type == "smoothing" and smoothing_mode == "mesh":
        mesh_before = o3d.io.read_triangle_mesh(input_file)
        if len(mesh_before.vertices) == 0 or len(mesh_before.triangles) == 0:
            raise ValueError('smoothing_mode="mesh" には入力メッシュの三角形面が必要です。')
        xyz, attack_triangles, _ = DW2F.remove_unreferenced_vertices(
            np.asarray(mesh_before.vertices), np.asarray(mesh_before.triangles)
        )
        triangles = None  # 埋込みは入力点群からメッシュを再構築する。
    elif extraction_mode == "point_cloud":
        source = o3d.io.read_point_cloud(input_file)
        xyz = np.asarray(source.points).copy()
        if not len(xyz):
            raise ValueError("入力点群が空です。")
        triangles = None
    elif extraction_mode == "mesh":
        mesh_before = o3d.io.read_triangle_mesh(input_file)
        if len(mesh_before.vertices) == 0 or len(mesh_before.triangles) == 0:
            raise ValueError("meshモードには三角形面を含むモデルが必要です。")
        raw_vertices = np.asarray(mesh_before.vertices)
        raw_triangles = np.asarray(mesh_before.triangles)
        isolated_indices = DW2F.find_unreferenced_vertex_indices(raw_vertices, raw_triangles)
        if show:
            DW2F.visualize_mesh_with_highlighted_vertices(mesh_before, highlighted_indices=isolated_indices)
        xyz, triangles, _ = DW2F.remove_unreferenced_vertices(raw_vertices, raw_triangles)
        attack_triangles = triangles
        print(f"[ElZein] 面に未参照の孤立頂点を {len(isolated_indices)} 個除去しました。")
    else:
        raise ValueError('extraction_mode must be "point_cloud" or "mesh"')
    pcd_before = o3d.geometry.PointCloud()
    pcd_before.points = o3d.utility.Vector3dVector(xyz)
    pcd_before = DW2F.normalize_point_cloud(pcd_before)
    pcd_before = DW2F.add_colors(pcd_before, color="grad")
    xyz = np.asarray(pcd_before.points).copy()
    colors = np.asarray(pcd_before.colors).copy()

    # 3. 埋め込みビット生成
    watermark_bits = DW2F.image_to_bitarray(image_path, n=n)
    print(f"[Debug] 埋込ビット数：{len(watermark_bits)} ({n}x{n}画像)")

    # 4. 埋め込み処理
    start_embed = time.time()
    try:
        xyz_after, key_info = DW1ELZ.embed_watermark_elzein_mesh(
            xyz,
            triangles,
            watermark_bits,
            a=a,
            verbose=True,
        )
    except ValueError as error:
        raise RuntimeError(f"ElZeinの埋め込みに失敗しました: {error}") from error
    embed_time = time.time() - start_embed
    # Keep the pre-attack result: yellow visualization must show watermark
    # embedding changes, not changes introduced by the subsequent attack.
    xyz_embedded = xyz_after.copy()
    triangles_after = None if triangles is None else triangles.copy()
    attack_options = dict(noise_mode=noise_mode, smoothing_lambda=smoothing_lambda,
                          cropping_mode=cropping_mode, cropping_axis=cropping_axis,
                          downsampling_mode=downsampling_mode)
    if attack_type == "smoothing":
        if smoothing_mode == "mesh":
            xyz_after = DW2F.mesh_laplacian_smoothing_attack(
                xyz_after, attack_triangles, lambda_val=smoothing_lambda,
                iterations=int(attack_parameter),
            )
        elif smoothing_mode == "point_cloud":
            xyz_after = DW2F.smoothing_attack(
                xyz_after, lambda_val=smoothing_lambda, iterations=int(attack_parameter),
            )
        else:
            raise ValueError('smoothing_mode must be "mesh" or "point_cloud"')
    elif extraction_mode == "point_cloud":
        xyz_after = DW2F.apply_point_cloud_attack(
            xyz_after, attack_type, attack_parameter, attack_seed, **attack_options
        )
    else:
        xyz_after, triangles_after = DW2F.apply_mesh_attack(
            xyz_after, triangles_after, attack_type, attack_parameter, attack_seed, **attack_options
        )

    # 5. 抽出処理
    start_extract = time.time()
    extracted_bits = DW1ELZ.extract_watermark_elzein_mesh(
        xyz_after,
        xyz,
        triangles_after,
        key_info=key_info,
        verbose=True,
        coordinate_distance_factor=coordinate_distance_factor,
        correspondence_mode=correspondence_mode,
        one_to_one_candidates=one_to_one_candidates,
        one_to_one_workers=one_to_one_workers,
        extraction_mode=extraction_mode,
    )
    extract_time = time.time() - start_extract

    # 6. 視覚品質評価
    pcd_after = o3d.geometry.PointCloud()
    pcd_after.points = o3d.utility.Vector3dVector(xyz_after)
    if len(xyz_after) == len(colors):
        pcd_after.colors = o3d.utility.Vector3dVector(colors)
    print(pcd_after)
    if len(xyz_after) == len(xyz):
        DW2F.evaluate_psnr(pcd_before, pcd_after, by_index=True)
        # DW2F.evaluate_pc_msdm(pcd_before, pcd_after)
        DW2F.evaluate_p2d(pcd_before, pcd_after)
        DW2F.evaluate_point_ssim(pcd_before, pcd_after)
        if not show:
            DW2F.evaluate_angular_similarity(pcd_before, pcd_after)
    if show:
        DW2F.visualize_embedded_points(xyz, xyz_embedded)
        if triangles_after is not None:
            DW2F.visualize_triangle_mesh(xyz_after, triangles_after)
        angle = np.deg2rad(QUALITATIVE_VIEW_AZIMUTH)
        o3d.visualization.draw_geometries(
            [pcd_after], front=[np.sin(angle), 0.0, np.cos(angle)],
            up=[0.0, 1.0, 0.0], lookat=pcd_before.get_center(), zoom=0.7,
        )
        

    # 7. ロバスト性評価
    print(f"埋込ビット長：{len(watermark_bits)}")
    print(f"抽出ビット長：{len(extracted_bits)}")
    DW2F.evaluate_robustness(watermark_bits, extracted_bits)
    unknown_count = int(np.count_nonzero(np.asarray(extracted_bits) < 0))
    if unknown_count:
        print(f"[ElZein] undecodable watermark bits: {unknown_count}")
    display_bits = np.where(np.asarray(extracted_bits) < 0, 0, extracted_bits)
    DW2F.bitarray_to_image(
        display_bits, n=n, save_path="bmp/recovered/elzein_recovered.bmp"
    )

    # 8. 固有評価
    print("[ElZein] Portion 2-only / grouped redundant majority voting")
    print(f"[ElZein] scaling factor a: {a}")
    print(f"[ElZein] spatial carrier clusters: {len(key_info.carrier_clusters)}")
    print(f"[ElZein] carrier vertices: {len(key_info.carrier_indices)}")
    print(f"埋込時間: {embed_time:.2f}秒")
    print(f"抽出時間: {extract_time:.2f}秒\n")
