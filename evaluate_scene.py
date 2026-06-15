import os  
import sys  
sys.path.append("/home/zhaozixuan/PartCrafter-main")  
import json  
import numpy as np  
import pandas as pd  
import trimesh  

from tqdm import tqdm  
from scipy.optimize import linear_sum_assignment  

from src.utils.metric_utils import (  
    compute_mutual_nearest_distance,  
)  

def find_gt_scene_dir(gt_root, scene_name):  
    for root, dirs, files in os.walk(gt_root):  
        if os.path.basename(root) == scene_name:  
            return root  
    return None  

################################################################################  
# ICP ALIGNMENT  
################################################################################  

def icp_align(src_points, tgt_points):  
    """  
    ICP alignment using trimesh.  
    """  
    matrix, aligned_points, cost = trimesh.registration.icp(  
        src_points,  
        tgt_points,  
        max_iterations=50,  
    )  
    aligned_points = np.asarray(aligned_points)  
    return aligned_points  

################################################################################  
# SAMPLE MESH  
################################################################################  

def sample_mesh(mesh, n=20000):  
    if len(mesh.vertices) == 0:  
        raise ValueError("Empty mesh")  
    points = mesh.sample(n)  
    return points  

################################################################################  
# LOAD GT SURFACE  
################################################################################  

def load_gt_surface(npy_path):  
    data = np.load(  
        npy_path,  
        allow_pickle=True,  
    ).item()  
    points = data["surface_points"]  
    if points.shape[1] != 3:  
        raise ValueError(f"Invalid surface point shape: {points.shape}")  
    return points.astype(np.float32)  

################################################################################  
# LOAD MESH  
################################################################################  

def load_mesh(mesh_path):  
    mesh = trimesh.load(mesh_path, force='mesh')  
    if isinstance(mesh, trimesh.Scene):  
        mesh = trimesh.util.concatenate(mesh.dump())  
    return mesh  

################################################################################  
# POINT CLOUD METRICS  
################################################################################  

def compute_cd_f1_from_points(  
    pred_points,  
    gt_points,  
    threshold=0.1,  
):  
    min_1_to_2, min_2_to_1 = compute_mutual_nearest_distance(  
        pred_points,  
        gt_points,  
    )  
    chamfer = np.mean(min_1_to_2) + np.mean(min_2_to_1)  
    precision_1 = np.mean((min_1_to_2 < threshold).astype(np.float32))  
    precision_2 = np.mean((min_2_to_1 < threshold).astype(np.float32))  
      
    f1 = (2 * precision_1 * precision_2 / (precision_1 + precision_2 + 1e-8))  
    return chamfer, f1  

################################################################################  
# BBOX CENTER & NORMALIZATION  
################################################################################  

def get_bbox_center_from_points(points):  
    mins = points.min(axis=0)  
    maxs = points.max(axis=0)  
    return (mins + maxs) / 2.0  

def normalize_points(points):  
    """  
    Mesh Normalization: Center to origin based on bounding box and scale to unit radius.  
    """  
    center = get_bbox_center_from_points(points)  
    pts_centered = points - center  
    scale = np.max(np.linalg.norm(pts_centered, axis=1))  
    if scale < 1e-8:  
        scale = 1.0  
    return pts_centered / scale  

################################################################################  
# PART INDEPENDENCE (Average IoU)  
################################################################################  

def voxelize_points(points, resolution=64):  
    """  
    Voxelize points into a 3D grid of given resolution.  
    Returns a binary 3D array of shape (resolution, resolution, resolution).  
    """  
    # Normalize points to [0, 1] range based on their bounding box  
    min_pts = points.min(axis=0)  
    max_pts = points.max(axis=0)  
    extent = max_pts - min_pts  
    
    # Handle degenerate case where extent is zero  
    if np.any(extent < 1e-8):  
        extent = np.where(extent < 1e-8, 1.0, extent)  
    
    # Normalize to [0, 1]  
    normalized = (points - min_pts) / extent  
    
    # Scale to grid resolution and convert to indices  
    indices = (normalized * (resolution - 1)).astype(np.int32)  
    indices = np.clip(indices, 0, resolution - 1)  
    
    # Create voxel grid  
    voxel_grid = np.zeros((resolution, resolution, resolution), dtype=np.bool_)  
    voxel_grid[indices[:, 0], indices[:, 1], indices[:, 2]] = True  
    
    return voxel_grid  

def compute_voxel_iou(voxel_a, voxel_b):  
    """  
    Compute IoU between two binary voxel grids.  
    """  
    intersection = np.logical_and(voxel_a, voxel_b).sum()  
    union = np.logical_or(voxel_a, voxel_b).sum()  
    
    if union == 0:  
        return 0.0  
    return float(intersection) / float(union)  

def compute_part_independence(pred_infos, resolution=64):  
    """  
    Compute Average IoU between all pairs of predicted parts.  
    This measures how independent/separate the predicted parts are from each other.  
    """  
    if len(pred_infos) < 2:  
        return 0.0  # No pairs to compare
    
    # Voxelize all predicted parts  
    voxel_grids = []  
    for info in pred_infos:  
        points = info["points"]  
        voxel_grid = voxelize_points(points, resolution)  
        voxel_grids.append(voxel_grid)  
    
    # Compute pairwise IoU  
    iou_values = []  
    n_parts = len(voxel_grids)  
    for i in range(n_parts):  
        for j in range(i + 1, n_parts):  
            iou = compute_voxel_iou(voxel_grids[i], voxel_grids[j])  
            iou_values.append(iou)  
    
    if len(iou_values) == 0:  
        return 0.0  
    
    return float(np.mean(iou_values))

################################################################################  
# MATCHING  
################################################################################  

def match_pred_to_gt(  
    gt_dir,  
    pred_dir,  
    object_ids,  
):  
    # GT OBJECTS  
    gt_infos = []  
    for object_id in object_ids:  
        gt_npy = os.path.join(gt_dir, f"{object_id}.npy")  
        if not os.path.exists(gt_npy):  
            print(f"[Missing GT] {gt_npy}")  
            continue  
        gt_points = load_gt_surface(gt_npy)  
        gt_infos.append({  
            "object_id": object_id,  
            "points": gt_points,  
            "center": get_bbox_center_from_points(gt_points),  
        })  

    # PRED OBJECTS  
    pred_infos = []  
    pred_files = sorted([  
        f for f in os.listdir(pred_dir)  
        if f.startswith("part_") and f.endswith(".glb")  
    ])  

    for pred_file in pred_files:  
        pred_path = os.path.join(pred_dir, pred_file)  
        try:  
            mesh = load_mesh(pred_path)  
            if len(mesh.vertices) == 0:  
                print(f"[Empty Mesh] {pred_file}")  
                continue  
            pred_points = sample_mesh(mesh, 5000)  
            pred_infos.append({  
                "file": pred_file,  
                "mesh": mesh,  
                "points": pred_points,  
                "center": get_bbox_center_from_points(pred_points),  
            })  
        except Exception as e:  
            print(f"[ERROR loading {pred_file}] {e}")  

    # MATCHING  
    matches = []  
    if len(gt_infos) > 0 and len(pred_infos) > 0:  
        cost_matrix = np.zeros((len(gt_infos), len(pred_infos)))  
        for i, gt_item in enumerate(gt_infos):  
            for j, pred_item in enumerate(pred_infos):  
                dist = np.linalg.norm(gt_item["center"] - pred_item["center"])  
                cost_matrix[i, j] = dist  

        row_ind, col_ind = linear_sum_assignment(cost_matrix)  
        for gt_idx, pred_idx in zip(row_ind, col_ind):  
            matches.append({  
                "gt_object_id": gt_infos[gt_idx]["object_id"],  
                "gt_points": gt_infos[gt_idx]["points"],  
                "pred_file": pred_infos[pred_idx]["file"],  
                "pred_mesh": pred_infos[pred_idx]["mesh"],  
            })  

    # Return GT and PRED lists for capturing missing/extra parts  
    return matches, gt_infos, pred_infos  


################################################################################  
# EVALUATE SCENE  
################################################################################  

def evaluate_scene(  
    gt_dir,  
    pred_dir,  
    object_ids,  
    threshold=0.1,  
):  
    object_cd_list = []  
    object_f1_list = []  

    # 1. MATCH OBJECTS (extract all real components and predicted components)  
    matches, gt_infos, pred_infos = match_pred_to_gt(  
        gt_dir,  
        pred_dir,  
        object_ids,  
    )  

    if len(gt_infos) == 0 or len(pred_infos) == 0:  
        print(f"[WARNING] Missing GT or Pred to compute Scene metrics in {pred_dir}")  
        return None  

    ########################################################################  
    # 2. OBJECT EVALUATION (per-component ICP & Mesh Normalization)  
    ########################################################################  
    for match in matches:  
        object_id = match["gt_object_id"]  
        gt_points = match["gt_points"]  
        pred_mesh = match["pred_mesh"]  

        print(f"[MATCH] {match['pred_file']} --> {object_id}")  
        pred_points = sample_mesh(pred_mesh, 20000)  

        # Mesh Normalization: normalize GT and Pred  
        gt_points_norm = normalize_points(gt_points)  
        pred_points_norm = normalize_points(pred_points)  

        # Per-Component ICP (based on Normalized point clouds)  
        pred_points_icp_norm = icp_align(pred_points_norm, gt_points_norm)  

        # Object Metrics calculation  
        cd, f1 = compute_cd_f1_from_points(  
            pred_points_icp_norm,  
            gt_points_norm,  
            threshold=threshold,  
        )  

        object_cd_list.append(cd)  
        object_f1_list.append(f1)  


    ########################################################################  
    # 3. SCENE EVALUATION (full scene ICP, no Normalization, consider missing/extra parts)  
    ########################################################################  

    # Aggregate all real component point clouds in the scene (including unmatched ones)  
    scene_gt_points = np.concatenate([info["points"] for info in gt_infos], axis=0)  

    # Aggregate all predicted component point clouds in the scene (including extra ones)  
    scene_pred_points_list = []  
    for info in pred_infos:  
        # Sample for full scene metrics, ensure each part has enough representative points  
        pred_pts = sample_mesh(info["mesh"], 20000)  
        scene_pred_points_list.append(pred_pts)  
    scene_pred_points = np.concatenate(scene_pred_points_list, axis=0)  

    # Full scene overall ICP matching (maintain original scene scale, no Normalization)  
    scene_pred_points_icp = icp_align(scene_pred_points, scene_gt_points)  

    # Scene-level metrics calculation  
    scene_cd, scene_f1 = compute_cd_f1_from_points(  
        scene_pred_points_icp,  
        scene_gt_points,  
        threshold=threshold,  
    )  

    ########################################################################  
    # 4. PART INDEPENDENCE (Average IoU between predicted parts)  
    ########################################################################  
    part_independence = compute_part_independence(pred_infos, resolution=64)

    ########################################################################  
    # RESULTS  
    ########################################################################  
    results = {  
        "scene_cd": float(scene_cd),  
        "scene_f1": float(scene_f1),  
        "object_cd": float(np.mean(object_cd_list)) if len(object_cd_list) > 0 else 0.0,  
        "object_f1": float(np.mean(object_f1_list)) if len(object_f1_list) > 0 else 0.0,  
        "part_independence": float(part_independence),  
        "num_matches": len(matches),  
        "num_gt": len(gt_infos),  
        "num_pred": len(pred_infos),  
    }  

    return results  

################################################################################  
# MAIN  
################################################################################  

def main():  
    gt_root = "/mnt/sda/zhaozixuan/3D-FRONT-TEST-SURFACE"  
    pred_root = "/mnt/sda/zhaozixuan/output_scene"  
    json_path = "/home/zhaozixuan/PartCrafter-main/midi_test_furniture_ids.json"  

    with open(json_path, 'r') as f:  
        all_object_ids = json.load(f)  

    scene_names = sorted([  
        d for d in os.listdir(pred_root)  
        if os.path.isdir(os.path.join(pred_root, d))  
    ])  

    if len(scene_names) != len(all_object_ids):  
        print(  
            f"[WARNING] scene number mismatch: "  
            f"{len(scene_names)} vs {len(all_object_ids)}"  
        )  

    all_results = []  
    for scene_idx, scene_name in enumerate(tqdm(scene_names)):  
        if scene_idx >= len(all_object_ids):  
            break  

        object_ids = all_object_ids[scene_idx]  
        gt_dir = find_gt_scene_dir(gt_root, scene_name,)  
        pred_dir = os.path.join(pred_root, scene_name)  

        if not os.path.exists(gt_dir):  
            print(f"[Missing GT Dir] {gt_dir}")  
            continue  

        if not os.path.exists(pred_dir):  
            print(f"[Missing Pred Dir] {pred_dir}")  
            continue  

        try:  
            results = evaluate_scene(gt_dir, pred_dir, object_ids)  
            if results is None:  
                continue  

            results["scene"] = scene_name  
            all_results.append(results)  

            print(f"\n[{scene_name}]")  
            for k, v in results.items():  
                if isinstance(v, float):  
                    print(f"{k}: {v:.6f}")  
                else:  
                    print(f"{k}: {v}")  

        except Exception as e:  
            print(f"[ERROR] {scene_name}: {e}")  

    if len(all_results) == 0:  
        print("No valid results.")  
        return  

    df = pd.DataFrame(all_results)  

    mean_metrics = df.mean(numeric_only=True)  
    print("\n================ FINAL RESULTS ================\n")  
    for k, v in mean_metrics.items():  
        print(f"{k}: {v:.6f}")  

    save_path = "evaluation_results.csv"  
    df.to_csv(save_path, index=False)  
    print(f"\nSaved to {save_path}")  

if __name__ == "__main__":  
    main()
