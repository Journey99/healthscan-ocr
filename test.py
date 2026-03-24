from paddleocr import PaddleOCR

ocr = PaddleOCR(
    lang="korean",
    use_textline_orientation=True,
)

result = ocr.predict("testimg.jpeg")

texts = []

# PaddleOCR 버전에 따라 반환 포맷이 달라질 수 있어 둘 다 처리합니다.
if isinstance(result, list):
    for item in result:
        if isinstance(item, dict) and "rec_texts" in item:
            texts.extend(item["rec_texts"])
        elif isinstance(item, (list, tuple)):
            for line in item:
                try:
                    texts.append(line[1][0])
                except (TypeError, IndexError, KeyError):
                    continue

for t in texts:
    print(t)


# from paddleocr import PaddleOCR
# from paddleocr.tools.infer.utility import draw_ocr
# from PIL import Image

# ocr = PaddleOCR(lang='korean')

# result = ocr.ocr("test.jpg")

# image = Image.open("test.jpg").convert("RGB")

# boxes = [line[0] for line in result]
# txts = [line[1][0] for line in result]
# scores = [line[1][1] for line in result]

# im_show = draw_ocr(image, boxes, txts, scores)
# Image.fromarray(im_show).show()