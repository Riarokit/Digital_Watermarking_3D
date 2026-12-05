import time

import numpy as np
import open3d as o3d

import DW1_LIU_func as DW1LIU
import DW1_X1_func as DW1X1
import DW2_func as DW2F


if __name__ == '__main__':
    """Liu らの球殻分布を用いた点群透かしを実行・評価する。

    attack_type / attack_parameter:
        none、noise（率%）、smoothing（反復数）、cropping（保持率）、
        downsampling（voxelサイズ%）、reordering（並べ替え率）。
    曲率の推定は点群近傍の二次曲面を用いる論文未指定部分の補完。
    extraction_mode: saved / correspondence_center / correspondence_delta。
    correspondence_center は元点群の中心で対応キャリアの平均半径差を判定。
    correspondence_delta は対応する非キャリアで中心を再構築して半径差を判定。
    correspondence_mode: coordinate / auto / index / hk / auction / bidir。
    攻撃後の座標系が変わった場合の位置合わせは実装していない。
    """
    # === 埋込設定 ===
    image_path = 'bmp/original/watermark8.bmp'
    n = 8
    target_psnr = 60.0
    curvature_neighbors = 24
    # === 抽出・対応付け設定 ===
    extraction_mode = 'correspondence_center'  # saved / correspondence_center / correspondence_delta
    correspondence_mode = 'bidir'  # coordinate / auto / index / hk / auction / bidir
    coordinate_distance_factor = 8.0
    one_to_one_candidates = DW1X1.ONE_TO_ONE_CANDIDATES
    one_to_one_workers = 0
    # === 可視化設定 ===
    show = False
    QUALITATIVE_VIEW_AZIMUTH = 0
    # === 攻撃設定 ===
    attack_type = 'cropping'
    attack_parameter = 0.3
    attack_seed = 42
    noise_mode = 'gaussian'
    smoothing_mode = 'mesh'
    smoothing_lambda = 0.1
    cropping_mode = 'axis'
    cropping_axis = 2
    downsampling_mode = 'voxel'

    # 1. データ取得
    # input_file = 'C:/bun_zipper.ply'
    input_file = 'C:/dragon.ply'
    # input_file = 'C:/Armadillo.ply'
    mesh_before = o3d.io.read_triangle_mesh(input_file)
    if len(mesh_before.vertices) == 0 or len(mesh_before.triangles) == 0:
        raise ValueError('共通攻撃処理には三角形面を含むモデルが必要です。')

    # 2. 前処理
    raw_vertices = np.asarray(mesh_before.vertices)
    raw_triangles = np.asarray(mesh_before.triangles)
    isolated_indices = DW2F.find_unreferenced_vertex_indices(raw_vertices, raw_triangles)
    if show:
        DW2F.visualize_mesh_with_highlighted_vertices(mesh_before, highlighted_indices=isolated_indices)
    xyz, triangles, _ = DW2F.remove_unreferenced_vertices(raw_vertices, raw_triangles)
    pcd_before = o3d.geometry.PointCloud()
    pcd_before.points = o3d.utility.Vector3dVector(xyz)
    pcd_before = DW2F.normalize_point_cloud(pcd_before)
    pcd_before = DW2F.add_colors(pcd_before, color='grad')
    xyz = np.asarray(pcd_before.points).copy()
    colors = np.asarray(pcd_before.colors).copy()
    print(f'[Liu] 面に未参照の孤立頂点を {len(isolated_indices)} 個除去しました。')

    # 3. 埋め込みビット生成
    watermark_bits = DW2F.image_to_bitarray(image_path, n=n)
    print(f'[Debug] 埋込ビット数：{len(watermark_bits)} ({n}x{n}画像)')

    # 4. 埋め込み処理
    start_embed = time.time()
    xyz_after, key_info = DW1LIU.embed_watermark_liu(
        xyz, watermark_bits, target_psnr=target_psnr, neighbors=curvature_neighbors
    )
    embed_time = time.time() - start_embed
    xyz_embedded = xyz_after.copy()
    triangles_after = triangles.copy()
    if attack_type == 'smoothing' and smoothing_mode == 'point_cloud':
        xyz_after = DW2F.smoothing_attack(
            xyz_after, lambda_val=smoothing_lambda, iterations=int(attack_parameter)
        )
    elif attack_type == 'smoothing' and smoothing_mode != 'mesh':
        raise ValueError('smoothing_mode must be "mesh" or "point_cloud"')
    else:
        xyz_after, triangles_after = DW2F.apply_mesh_attack(
            xyz_after, triangles_after, attack_type, attack_parameter, attack_seed,
            noise_mode=noise_mode, smoothing_lambda=smoothing_lambda,
            cropping_mode=cropping_mode, cropping_axis=cropping_axis,
            downsampling_mode=downsampling_mode,
        )

    # 5. 抽出処理
    start_extract = time.time()
    extracted_bits = DW1LIU.extract_watermark_liu(
        xyz_after, key_info, verbose=True, extraction_mode=extraction_mode,
        original_points=xyz, correspondence_mode=correspondence_mode,
        coordinate_distance_factor=coordinate_distance_factor,
        one_to_one_candidates=one_to_one_candidates,
        one_to_one_workers=one_to_one_workers,
    )
    extract_time = time.time() - start_extract

    # 6. 視覚品質評価
    pcd_embedded = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_embedded))
    print('[Liu] 埋込直後の品質:')
    DW2F.evaluate_psnr(pcd_before, pcd_embedded, by_index=True)
    pcd_after = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(xyz_after))
    if len(xyz_after) == len(colors):
        pcd_after.colors = o3d.utility.Vector3dVector(colors)
    if len(xyz_after) == len(xyz):
        DW2F.evaluate_p2d(pcd_before, pcd_after)
        DW2F.evaluate_point_ssim(pcd_before, pcd_after)
        if not show:
            DW2F.evaluate_angular_similarity(pcd_before, pcd_after)
    if show:
        DW2F.visualize_embedded_points(xyz, xyz_embedded)
        DW2F.visualize_triangle_mesh(xyz_after, triangles_after)
        angle = np.deg2rad(QUALITATIVE_VIEW_AZIMUTH)
        o3d.visualization.draw_geometries(
            [pcd_after], front=[np.sin(angle), 0.0, np.cos(angle)],
            up=[0.0, 1.0, 0.0], lookat=pcd_before.get_center(), zoom=0.7,
        )

    # 7. ロバスト性評価
    print(f'埋込ビット長：{len(watermark_bits)}')
    print(f'抽出ビット長：{len(extracted_bits)}')
    DW2F.evaluate_robustness(watermark_bits, extracted_bits)
    display_bits = np.where(extracted_bits < 0, 0, extracted_bits)
    DW2F.bitarray_to_image(display_bits, n=n, save_path='bmp/recovered/liu_recovered.bmp')

    # 8. 固有評価
    print(f'[Liu] 指数: bit=1 {key_info.exponent_one:.6f}, bit=0 {key_info.exponent_zero:.6f}')
    print(f'[Liu] 抽出方式: {extraction_mode}')
    print(f'[Liu] キャリアなしリング: {np.count_nonzero(key_info.carrier_counts == 0)}')
    print(f'[Liu] キャリア頂点数: {key_info.carrier_counts.sum()}')
    print(f'埋込時間: {embed_time:.2f}秒')
    print(f'抽出時間: {extract_time:.2f}秒\n')
