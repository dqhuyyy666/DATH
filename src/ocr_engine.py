import cv2
import logging
from paddleocr import PaddleOCR

# Tắt log rườm rà thông qua module logging chuẩn của Python
logging.getLogger("ppocr").setLevel(logging.ERROR)

class OCREngine:
    def __init__(self, lang: str = "en"):
        # Bỏ tham số show_log=False
        # Dùng use_textline_orientation=True thay cho use_angle_cls ở bản mới
        self.ocr = PaddleOCR(
            use_textline_orientation=True,
            lang=lang,
            enable_mkldnn=False
        )

    def recognize_cell_crop(self, crop_img, data_type: str = "text") -> str:
        if crop_img is None or crop_img.size == 0:
            return ""

        # Thêm viền trắng 10px xung quanh ô cắt để không mất nét chữ ở sát mép
        padded_img = cv2.copyMakeBorder(
            crop_img, 10, 10, 10, 10,
            cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )

        try:
            # Ở PaddleOCR bản mới (3.x), hàm predict() được dùng thay cho ocr(..., cls=True)
            results = self.ocr.predict(padded_img)
            if not results:
                return ""

            extracted_items = []
            for res in results:
                # Kết quả trả về dạng dict chứa 'rec_texts' và 'rec_polys' (hoặc 'dt_polys')
                rec_texts = res.get("rec_texts", [])
                polys = res.get("rec_polys", res.get("dt_polys", []))

                for idx, text in enumerate(rec_texts):
                    text_clean = str(text).strip()
                    if not text_clean:
                        continue
                    # Lấy tọa độ Y góc trên bên trái để sắp xếp thứ tự dòng từ trên xuống dưới
                    y_coord = polys[idx][0][1] if idx < len(polys) else idx
                    extracted_items.append((y_coord, text_clean))

            if not extracted_items:
                return ""

            # Sắp xếp các dòng chữ theo chiều dọc (từ trên xuống dưới)
            extracted_items.sort(key=lambda item: item[0])
            return " ".join([item[1] for item in extracted_items])

        except Exception as e:
            print(f"[PaddleOCR Error]: {e}")
            return ""