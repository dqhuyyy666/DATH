import cv2
import logging
from paddleocr import PaddleOCR

logging.getLogger("ppocr").setLevel(logging.ERROR)


class OCREngine:
    def __init__(self, lang: str = "en"):
        self.ocr = PaddleOCR(
            device="cpu",
            lang=lang,
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            ocr_version="PP-OCRv4",
            enable_mkldnn=False
        )

    def recognize_cell_crop(self, crop_img) -> str:
        if crop_img is None or crop_img.size == 0:
            return ""

        padded_img = cv2.copyMakeBorder(
            crop_img, 10, 10, 10, 10,
            cv2.BORDER_CONSTANT, value=(255, 255, 255)
        )

        try:
            results = self.ocr.predict(padded_img)
            if not results:
                return ""

            res = results[0]
            rec_texts = res.get("rec_texts", [])
            polys = res.get("rec_polys", res.get("dt_polys", []))

            extracted_items = []
            for idx, text in enumerate(rec_texts):
                text_clean = str(text).strip()
                if not text_clean:
                    continue
                y_coord = polys[idx][0][1] if idx < len(polys) else idx
                extracted_items.append((y_coord, text_clean))

            extracted_items.sort(key=lambda item: item[0])
            return " ".join([item[1] for item in extracted_items])

        except Exception as e:
            print(f"[PaddleOCR Error]: {e}")
            return ""