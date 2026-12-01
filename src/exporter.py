import numpy as np
import cv2
import openpyxl
from openpyxl.styles import Alignment, Border, Side

def compute_polygon_iou(pts1, pts2):
    """Tính tỷ lệ chồng lấn (Intersection over Minimum Area) giữa 2 đa giác."""
    poly1 = np.array(pts1, dtype=np.int32)
    poly2 = np.array(pts2, dtype=np.int32)
    
    x1, y1, w1, h1 = cv2.boundingRect(poly1)
    x2, y2, w2, h2 = cv2.boundingRect(poly2)
    
    # Kiểm tra nhanh nếu bounding box không giao nhau
    if x1 > x2 + w2 or x2 > x1 + w1 or y1 > y2 + h2 or y2 > y1 + h1:
        return 0.0

    min_x, min_y = min(x1, x2), min(y1, y2)
    max_x, max_y = max(x1 + w1, x2 + w2), max(y1 + h1, y2 + h2)
    w, h = max_x - min_x + 1, max_y - min_y + 1
    
    if w <= 0 or h <= 0:
        return 0.0

    mask1 = np.zeros((h, w), dtype=np.uint8)
    mask2 = np.zeros((h, w), dtype=np.uint8)
    
    cv2.fillPoly(mask1, [poly1 - [min_x, min_y]], 1)
    cv2.fillPoly(mask2, [poly2 - [min_x, min_y]], 1)
    
    inter = np.logical_and(mask1, mask2).sum()
    area1, area2 = mask1.sum(), mask2.sum()
    min_area = min(area1, area2)
    
    return inter / min_area if min_area > 0 else 0.0

def filter_duplicate_cells(cells, overlap_thresh=0.6):
    """Loại bỏ các khung đa giác trùng lặp hoặc khung lớn đè lên khung nhỏ."""
    if not cells:
        return []
    # Ưu tiên giữ các ô có confidence cao hơn (nếu có trường 'conf'), hoặc diện tích nhỏ gọn hơn
    sorted_cells = sorted(
        cells,
        key=lambda c: c.get("conf", 1.0),
        reverse=True
    )
    kept = []
    for cell in sorted_cells:
        is_dup = False
        for k_cell in kept:
            if compute_polygon_iou(cell["points"], k_cell["points"]) > overlap_thresh:
                is_dup = True
                break
        if not is_dup:
            kept.append(cell)
    return kept

def extract_cell_geometry(cell):
    """Trích xuất trung điểm cạnh trái, cạnh phải và tâm X của đa giác."""
    pts = np.array(cell["points"], dtype=np.float32)
    min_x, max_x = np.min(pts[:, 0]), np.max(pts[:, 0])
    min_y, max_y = np.min(pts[:, 1]), np.max(pts[:, 1])
    width = max(max_x - min_x, 1.0)
    
    # Lấy các điểm nằm gần mép trái (trong khoảng 20% chiều rộng từ trái sang)
    left_pts = pts[pts[:, 0] <= min_x + 0.2 * width]
    left_mid_y = np.mean(left_pts[:, 1]) if len(left_pts) > 0 else (min_y + max_y) / 2.0
    
    # Lấy các điểm nằm gần mép phải (trong khoảng 20% chiều rộng từ phải sang)
    right_pts = pts[pts[:, 0] >= max_x - 0.2 * width]
    right_mid_y = np.mean(right_pts[:, 1]) if len(right_pts) > 0 else (min_y + max_y) / 2.0
    
    # Ước lượng chiều cao thực tế tại mép trái để làm ngưỡng so khớp
    left_h = (np.max(left_pts[:, 1]) - np.min(left_pts[:, 1])) if len(left_pts) > 1 else (max_y - min_y)
    
    return {
        "cell": cell,
        "left_x": min_x,
        "right_x": max_x,
        "center_x": (min_x + max_x) / 2.0,
        "left_mid_y": left_mid_y,
        "right_mid_y": right_mid_y,
        "height": max(left_h, 15.0)
    }

def assign_column_anchors(geo_cells):
    """Gom cụm tọa độ center_x để cố định chỉ số cột cho toàn bảng."""
    if not geo_cells:
        return 0
    sorted_by_x = sorted(geo_cells, key=lambda g: g["center_x"])
    
    # Tính chiều rộng trung bình làm ngưỡng gom cụm cột
    widths = [g["right_x"] - g["left_x"] for g in sorted_by_x]
    col_thresh = max(np.median(widths) * 0.45, 25.0)
    
    anchors = []  # Lưu danh sách trung tâm X của từng cột
    for g in sorted_by_x:
        cx = g["center_x"]
        if not anchors:
            anchors.append([cx])
        else:
            # Tìm cột gần nhất
            diffs = [abs(cx - np.mean(a)) for a in anchors]
            min_idx = int(np.argmin(diffs))
            if diffs[min_idx] <= col_thresh:
                anchors[min_idx].append(cx)
            else:
                anchors.append([cx])
                
    col_centers = [np.mean(a) for a in anchors]
    for g in geo_cells:
        diffs = [abs(g["center_x"] - cc) for cc in col_centers]
        g["col_idx"] = int(np.argmin(diffs))
        
    return len(col_centers)

def export_cells_to_excel(parsed_cells, output_path):
    # 1. Lọc bỏ các khung nhận diện trùng lặp
    clean_cells = filter_duplicate_cells(parsed_cells, overlap_thresh=0.6)
    if not clean_cells:
        wb = openpyxl.Workbook()
        wb.save(output_path)
        return

    # 2. Trích xuất đặc trưng hình học cục bộ và phân cụm cột
    geo_cells = [extract_cell_geometry(c) for c in clean_cells]
    num_cols = assign_column_anchors(geo_cells)
    
    # 3. Nối các ô thành từng hàng từ trái sang phải (Edge-to-Edge Chaining)
    unassigned = sorted(geo_cells, key=lambda g: (g["left_x"], g["left_mid_y"]))
    rows = []
    
    while unassigned:
        # Bắt đầu một hàng mới từ ô có left_x nhỏ nhất (và cao nhất nếu cùng cột)
        current = unassigned.pop(0)
        current_row = [current]
        
        while True:
            # Tìm ứng viên nằm bên phải ô hiện tại và có left_mid_y khớp với right_mid_y
            y_tol = current["height"] * 0.6
            candidates = [
                g for g in unassigned
                if g["center_x"] > current["center_x"] + 10
                and abs(g["left_mid_y"] - current["right_mid_y"]) <= y_tol
            ]
            if not candidates:
                break
            # Chọn ô gần nhất về bên phải
            next_cell = min(candidates, key=lambda g: g["left_x"])
            unassigned.remove(next_cell)
            current_row.append(next_cell)
            current = next_cell
            
        rows.append(current_row)

    # 4. Sắp xếp thứ tự các hàng từ trên xuống dưới theo điểm đầu hàng
    rows.sort(key=lambda r: r[0]["left_mid_y"])

    # 5. Xuất ra file Excel đúng vị trí hàng và cột
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Extracted_Table"
    
    thin_border = Border(
        left=Side(style='thin'), right=Side(style='thin'),
        top=Side(style='thin'), bottom=Side(style='thin')
    )

    for r_idx, row_cells in enumerate(rows, start=1):
        for g in row_cells:
            c_idx = g["col_idx"] + 1
            text = g["cell"].get("text", "").strip()
            
            # Nếu 2 mảnh trong cùng 1 hàng rơi vào cùng 1 cột, nối nội dung lạiq
            existing = ws.cell(row=r_idx, column=c_idx).value
            if existing:
                text = f"{existing} {text}".strip()
                
            excel_cell = ws.cell(row=r_idx, column=c_idx, value=text)
            excel_cell.alignment = Alignment(wrap_text=True, vertical="center")
            excel_cell.border = thin_border

    # Tự động căn chỉnh độ rộng cột cho dễ nhìn
    for col in ws.columns:
        max_len = 0
        col_letter = col[0].column_letter
        for cell in col:
            val = str(cell.value or "")
            max_len = max(max_len, len(val))
        ws.column_dimensions[col_letter].width = min(max_len + 5, 50)

    try:
        wb.save(output_path)
    except PermissionError:
        print(f"[Lỗi] File {output_path} đang được mở trong Excel. Vui lòng đóng file và chạy lại!")