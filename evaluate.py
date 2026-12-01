import os
import glob
import time
import yaml
import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from ultralytics import YOLO

# Import các hàm tái cấu trúc bảng hiện có trong dự án của bạn
from src.exporter import filter_duplicate_cells, extract_cell_geometry, assign_column_anchors

def reconstruct_grid_structure(parsed_cells):
    """Tái cấu trúc lưới hàng/cột từ danh sách đa giác ô để đếm số hàng, số cột và tổng số ô."""
    clean_cells = filter_duplicate_cells(parsed_cells, overlap_thresh=0.6)
    if not clean_cells:
        return 0, 0, 0

    geo_cells = [extract_cell_geometry(c) for c in clean_cells]
    assign_column_anchors(geo_cells)

    unassigned = sorted(geo_cells, key=lambda g: (g["left_x"], g["left_mid_y"]))
    rows = []
    while unassigned:
        current = unassigned.pop(0)
        current_row = [current]
        while True:
            y_tol = current["height"] * 0.6
            candidates = [
                g for g in unassigned
                if g["center_x"] > current["center_x"] + 10
                and abs(g["left_mid_y"] - current["right_mid_y"]) <= y_tol
            ]
            if not candidates:
                break
            next_cell = min(candidates, key=lambda g: g["left_x"])
            unassigned.remove(next_cell)
            current_row.append(next_cell)
            current = next_cell
        rows.append(current_row)

    num_rows = len(rows)
    num_cols = max((g["col_idx"] for g in geo_cells), default=-1) + 1
    return num_rows, num_cols, len(geo_cells)

def load_gt_polygons_from_txt(txt_path, img_w, img_h):
    """Đọc đa giác nhãn chuẩn từ file .txt của YOLO để tính cấu trúc bảng chuẩn."""
    gt_cells = []
    if not os.path.exists(txt_path):
        return gt_cells
    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= img_w
            coords[:, 1] *= img_h
            gt_cells.append({"points": coords.tolist(), "conf": 1.0})
    return gt_cells

def save_side_by_side_comparison(raw_img, gt_cells, pred_cells, save_path):
    """Vẽ ảnh so sánh: Bên trái = Nhãn chuẩn (Xanh lá), Bên phải = Dự đoán (Đỏ)."""
    gt_vis = raw_img.copy()
    for cell in gt_cells:
        pts = np.array(cell["points"], dtype=np.int32)
        cv2.polylines(gt_vis, [pts], isClosed=True, color=(0, 220, 0), thickness=2)

    pred_vis = raw_img.copy()
    for cell in pred_cells:
        pts = np.array(cell["points"], dtype=np.int32)
        cv2.polylines(pred_vis, [pts], isClosed=True, color=(0, 0, 255), thickness=2)

    # Thêm nhãn tiêu đề nhỏ ở góc trên mỗi khung ảnh
    cv2.putText(gt_vis, f"Ground Truth ({len(gt_cells)} cells)", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 180, 0), 2)
    cv2.putText(pred_vis, f"YOLOv8-Seg Pred ({len(pred_cells)} cells)", (15, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 0, 220), 2)

    compare_img = np.hstack([gt_vis, pred_vis])
    cv2.imwrite(save_path, compare_img)

def evaluate_all_without_json(weights_path, test_cases_dir, train_csv, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    error_dir = os.path.join(output_dir, "error_samples")
    os.makedirs(error_dir, exist_ok=True)

    model = YOLO(weights_path)
    categories = ["TC01_Flat_Bordered", "TC02_Skewed", "TC03_V_Fold", "TC04_Borderless"]
    summary_records = []
    error_records = []

    for cat in categories:
        tc_folder = os.path.join(test_cases_dir, cat)
        if not os.path.exists(tc_folder):
            continue

        img_files = sorted(
            glob.glob(os.path.join(tc_folder, "*.jpg")) +
            glob.glob(os.path.join(tc_folder, "*.png")) +
            glob.glob(os.path.join(tc_folder, "*.jpeg"))
        )
        if not img_files:
            continue

        print(f"Đang đánh giá kịch bản: {cat} ({len(img_files)} ảnh)...")

        # 1. Chấm điểm YOLOv8-Seg (Precision, Recall, mAP@50, mAP@50-95)
        temp_yaml = f"temp_{cat}.yaml"
        with open(temp_yaml, "w", encoding="utf-8") as f:
            yaml.dump({"path": os.path.abspath(tc_folder), "train": ".", "val": ".", "names": {0: "cell"}}, f)

        metrics = model.val(data=temp_yaml, split="val", imgsz=1024, conf=0.25, iou=0.5, verbose=False)
        if os.path.exists(temp_yaml):
            os.remove(temp_yaml)

        p = float(metrics.seg.mp)
        r = float(metrics.seg.mr)
        f1 = (2 * p * r / (p + r)) if (p + r) > 0 else 0.0
        map50 = float(metrics.seg.map50)
        map50_95 = float(metrics.seg.map)

        # 2. Chấm điểm cấu trúc lưới (Hàng / Cột / Số ô) & Xuất ảnh so sánh lỗi
        cell_count_accs, grid_dim_matches, latencies = [], [], []

        for img_path in img_files:
            raw_img = cv2.imread(img_path)
            if raw_img is None:
                continue
            h, w = raw_img.shape[:2]
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            txt_path = os.path.join(tc_folder, f"{base_name}.txt")

            gt_cells = load_gt_polygons_from_txt(txt_path, w, h)
            if not gt_cells:
                continue
            gt_rows, gt_cols, gt_total = reconstruct_grid_structure(gt_cells)

            t0 = time.perf_counter()
            res = model.predict(source=raw_img, imgsz=1024, conf=0.25, iou=0.5, verbose=False)
            pred_cells = []
            if res and res[0].masks is not None:
                for poly, conf in zip(res[0].masks.xy, res[0].boxes.conf.cpu().numpy()):
                    if len(poly) >= 3:
                        pred_cells.append({"points": poly.tolist(), "conf": float(conf)})
            pred_rows, pred_cols, pred_total = reconstruct_grid_structure(pred_cells)
            latencies.append((time.perf_counter() - t0) * 1000.0)

            c_acc = max(0.0, 1.0 - abs(pred_total - gt_total) / max(gt_total, 1)) * 100.0
            dim_match = 100.0 if (pred_rows == gt_rows and pred_cols == gt_cols) else 0.0

            cell_count_accs.append(c_acc)
            grid_dim_matches.append(dim_match)

            # Phân loại nguyên nhân lỗi nếu có sai lệch
            if dim_match == 0.0 or pred_total != gt_total:
                if pred_total < gt_total:
                    err_type = "Sót ô / Gộp ô (False Negative)"
                elif pred_total > gt_total:
                    err_type = "Thừa ô / Tách đôi ô (False Positive)"
                else:
                    err_type = "Lệch hàng/cột (Layout Shift)"

                error_records.append({
                    "Test_Case": cat,
                    "Image": os.path.basename(img_path),
                    "Error_Type": err_type,
                    "GT_Grid": f"{gt_rows}x{gt_cols} ({gt_total} ô)",
                    "Pred_Grid": f"{pred_rows}x{pred_cols} ({pred_total} ô)",
                    "Cell_Count_Acc (%)": round(c_acc, 1)
                })

                # Lưu ảnh so sánh song song (Trái: Chuẩn, Phải: Dự đoán)
                comp_path = os.path.join(error_dir, f"COMPARE_{cat}_{base_name}.jpg")
                save_side_by_side_comparison(raw_img, gt_cells, pred_cells, comp_path)

        summary_records.append({
            "Test_Case": cat,
            "Samples": len(img_files),
            "Precision": round(p, 4),
            "Recall": round(r, 4),
            "F1_Score": round(f1, 4),
            "Mask_mAP@50": round(map50, 4),
            "Mask_mAP@50-95": round(map50_95, 4),
            "Cell_Count_Acc (%)": round(float(np.mean(cell_count_accs)), 2) if cell_count_accs else 0.0,
            "Exact_Grid_Dim (%)": round(float(np.mean(grid_dim_matches)), 2) if grid_dim_matches else 0.0,
            "Seg+Grid_Time (ms)": round(float(np.mean(latencies)), 1) if latencies else 0.0
        })

    df_summary = pd.DataFrame(summary_records)
    df_errors = pd.DataFrame(error_records)

    df_summary.to_csv(os.path.join(output_dir, "evaluation_summary_by_tc.csv"), index=False, encoding="utf-8-sig")
    if not df_errors.empty:
        df_errors = df_errors.sort_values(by="Cell_Count_Acc (%)", ascending=True)
        df_errors.to_csv(os.path.join(output_dir, "error_analysis_samples.csv"), index=False, encoding="utf-8-sig")

    print("\n=== BẢNG KẾT QUẢ ĐÁNH GIÁ THEO 4 KỊCH BẢN KIỂM THỬ ===")
    print(df_summary.to_string(index=False))

    if not df_errors.empty:
        print("\n=== DANH SÁCH CÁC MẪU CÓ SAI LỆCH CẤU TRÚC (ERROR ANALYSIS) ===")
        print(df_errors.to_string(index=False))

    # 3. Vẽ biểu đồ tổng hợp báo cáo
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    if os.path.exists(train_csv):
        df_tr = pd.read_csv(train_csv)
        df_tr.columns = df_tr.columns.str.strip()
        axes[0].plot(df_tr["epoch"], df_tr["train/seg_loss"], label="Train Seg Loss", linewidth=2)
        axes[0].plot(df_tr["epoch"], df_tr["val/seg_loss"], label="Val Seg Loss", linewidth=2, linestyle="--")
        axes[0].set_title("Hàm mất mát phân đoạn (Segmentation Loss)", fontweight="bold")
        axes[0].set_xlabel("Epoch")
        axes[0].set_ylabel("Loss")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend()

        axes[1].plot(df_tr["epoch"], df_tr["metrics/mAP50(M)"], label="Mask mAP@50", color="green", linewidth=2)
        axes[1].plot(df_tr["epoch"], df_tr["metrics/mAP50-95(M)"], label="Mask mAP@50-95", color="orange", linewidth=2)
        axes[1].set_title("Độ chính xác phân đoạn (Mask mAP)", fontweight="bold")
        axes[1].set_xlabel("Epoch")
        axes[1].set_ylabel("mAP")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend()

    if not df_summary.empty:
        x = np.arange(len(df_summary["Test_Case"]))
        w_bar = 0.35
        axes[2].bar(x - w_bar/2, df_summary["Mask_mAP@50"] * 100, w_bar, label="Mask mAP@50 (%)", color="#2b7bba")
        axes[2].bar(x + w_bar/2, df_summary["Cell_Count_Acc (%)"], w_bar, label="Cell Count Acc (%)", color="#2ca02c")
        axes[2].set_xticks(x)
        axes[2].set_xticklabels(df_summary["Test_Case"], rotation=15, ha="right")
        axes[2].set_ylim(0, 105)
        axes[2].set_title("Hiệu năng theo từng kịch bản kiểm thử", fontweight="bold")
        axes[2].set_ylabel("Tỷ lệ (%)")
        axes[2].grid(True, axis="y", alpha=0.3)
        axes[2].legend()

    plt.tight_layout()
    chart_path = os.path.join(output_dir, "report_evaluation_charts.png")
    plt.savefig(chart_path, dpi=300)
    print(f"\nĐã lưu toàn bộ bảng số liệu, biểu đồ và ảnh so sánh lỗi vào: {output_dir}")

if __name__ == "__main__":
    evaluate_all_without_json(
        weights_path="runs/seg/table_cell_seg_model/weights/best.pt",
        test_cases_dir="dataset_seg/test_cases",
        train_csv="runs/segment/table_cell_seg_fast/results.csv",
        output_dir="data/evaluation_results"
    )