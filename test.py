import os
import random
import shutil
import cv2
import numpy as np

def analyze_geometry_from_yolo_txt(txt_path, img_w, img_h):
    """Tính độ võng V-fold và góc nghiêng trung bình từ file nhãn đa giác YOLO."""
    if not os.path.exists(txt_path):
        return 0.0, 0.0

    angles = []
    v_curves = []

    with open(txt_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 7:
                continue
            coords = np.array([float(v) for v in parts[1:]], dtype=np.float32).reshape(-1, 2)
            coords[:, 0] *= img_w
            coords[:, 1] *= img_h

            min_x, max_x = np.min(coords[:, 0]), np.max(coords[:, 0])
            width = max_x - min_x
            if width < img_w * 0.25:
                continue

            left_y = np.mean(coords[coords[:, 0] <= min_x + 0.15 * width][:, 1])
            right_y = np.mean(coords[coords[:, 0] >= max_x - 0.15 * width][:, 1])

            angle = np.degrees(np.arctan2(right_y - left_y, width))
            angles.append(abs(angle))

            mid_pts = coords[(coords[:, 0] >= min_x + 0.35 * width) & (coords[:, 0] <= max_x - 0.35 * width)]
            if len(mid_pts) > 0:
                mid_y = np.mean(mid_pts[:, 1])
                expected_mid_y = (left_y + right_y) / 2.0
                v_curves.append(abs(mid_y - expected_mid_y))

    mean_angle = float(np.median(angles)) if angles else 0.0
    max_curve = float(np.percentile(v_curves, 80)) if v_curves else 0.0
    return mean_angle, max_curve

def detect_border_ratio(img):
    """Ước lượng mật độ đường kẻ ngang/dọc vật lý của bảng."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    thresh = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 15, 10
    )
    h, w = thresh.shape
    hor_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (max(w // 4, 20), 1))
    hor_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, hor_kernel)

    ver_kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (1, max(h // 6, 20)))
    ver_lines = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, ver_kernel)

    line_pixels = np.count_nonzero(hor_lines) + np.count_nonzero(ver_lines)
    return line_pixels / float(w * h)

def auto_categorize_test_set(images_dir, labels_dir, output_base_dir, max_per_category=5, seed=42):
    categories = ["TC01_Flat_Bordered", "TC02_Skewed", "TC03_V_Fold", "TC04_Borderless"]

    if os.path.exists(output_base_dir):
        shutil.rmtree(output_base_dir)
    for cat in categories:
        os.makedirs(os.path.join(output_base_dir, cat), exist_ok=True)

    valid_exts = (".jpg", ".jpeg", ".png", ".bmp")
    img_paths = []
    for root, _, files in os.walk(images_dir):
        for file in files:
            if file.lower().endswith(valid_exts):
                img_paths.append(os.path.join(root, file))

    random.seed(seed)
    random.shuffle(img_paths)

    counts = {cat: 0 for cat in categories}

    for img_path in img_paths:
        if all(c >= max_per_category for c in counts.values()):
            break

        img = cv2.imread(img_path)
        if img is None:
            continue
        h, w = img.shape[:2]

        rel_path = os.path.relpath(img_path, images_dir)
        base_rel = os.path.splitext(rel_path)[0]
        txt_path = os.path.join(labels_dir, f"{base_rel}.txt")
        if not os.path.exists(txt_path):
            txt_path = os.path.join(labels_dir, f"{os.path.splitext(os.path.basename(img_path))[0]}.txt")

        angle, curve = analyze_geometry_from_yolo_txt(txt_path, w, h)
        border_ratio = detect_border_ratio(img)

        if curve > 7.5:
            target_cat = "TC03_V_Fold"
        elif angle > 3.5:
            target_cat = "TC02_Skewed"
        elif border_ratio < 0.003:
            target_cat = "TC04_Borderless"
        else:
            target_cat = "TC01_Flat_Bordered"

        if counts[target_cat] < max_per_category:
            base_name = os.path.splitext(os.path.basename(img_path))[0]
            shutil.copy2(img_path, os.path.join(output_base_dir, target_cat, os.path.basename(img_path)))
            if os.path.exists(txt_path):
                shutil.copy2(txt_path, os.path.join(output_base_dir, target_cat, f"{base_name}.txt"))
            counts[target_cat] += 1

    print(f"=== KẾT QUẢ PHÂN LOẠI (TỔNG {sum(counts.values())} ẢNH) ===")
    for k, v in counts.items():
        print(f" - {k}: {v} ảnh")

if __name__ == "__main__":
    TEST_IMAGES_DIR = "dataset_seg/images"
    TEST_LABELS_DIR = "dataset_seg/labels"
    OUTPUT_TC_DIR = "dataset_seg/test_cases"

    auto_categorize_test_set(TEST_IMAGES_DIR, TEST_LABELS_DIR, OUTPUT_TC_DIR, max_per_category=5)