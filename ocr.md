# OCR (Optical Character Recognition)

## 📍 OCR 전체 구조
ocr은 파이프라인이다. 기본 구조는 거의 아래 형태다.
```
Input Image
   ↓
1. Preprocessing
   ↓
2. Text Detection
   ↓
3. Text Recognition
   ↓
4. Post-processing
```

### 1. Preprocessing
주요 작업
- 이미지 이진화
- 노이즈 제거
- 기울기 보정
- 해상도 보정
- 문서 영역 검출

대표 알고리즘
- Otsu threshold
- CLAHE
- Morphology
- Perspective transform

### 2. Text Detection
1. Segmentation 기반
[대표모델]
- DBNet (현재 많이 사용)
- PSENet
- PAN

2. Object Detection 기반
[대표모델]
- CRAFT (Character 간 관계 기반)
- EAST
- YOLO OCR variant

속도가 빠르고 실시간 서비스에 좋은 특징이 있다

### 3. Text Recognition
텍스트 영역 이미지를 받아서 문자열로 변환
1. 전통 OCR 모델 구조
> CNN -> RNN -> CTC

[대표모델]
- CRNN
- Rosetta (Facebook)

2. 최근 많이 쓰는 구조 (Transformer OCR)
vision transformer 기반 ocr
> ViT encoder + Transformer decoder

[대표모델]
- TrOCR
- PARSeq
- ABINet
- VisionLAN

정확도가 높고 Language modeling 포함이며 긴 문장에서 인식이 좋다.
특히 TrOCR은 요즘 많이 쓰는 모델 중 하나이다.


## 📍 주요 아키텍처 및 모델 분류
### Traditional Two-stage Models
1. PaddleOCR: 산업계에서 가장 널리 쓰이는 프레임워크다. PP-OCR 시리즈를 통해 경량화와 정확도 사이의 균형을 잘 맞췄으며, 한국어 지원이 강력하다.

2. EasyOCR: CRAFT와 CRNN을 기반으로 하며, 구현이 매우 간단해 프로토타이핑에 자주 사용된다.

### End-to-End Models
검출과 인식을 하나의 네트워크에서 동시에 수행하여 오차 누적을 줄이는 방식이다.

1. ABCNet: Bezier-curve를 이용해 휘어진 텍스트를 정교하게 검출한다.
2. SPTS: 텍스트를 일련의 포인트 시퀀스로 처리하여 인식을 수행한다.

## 📍 최근 트렌드 : VLM 및 Document 
최근 OCR은 단순 문자 인식을 넘어 **문서의 구조를 이해(VDU, Visual Document Understanding)**하는 방향으로 급격히 이동하고 있다.

1. Donut (OCR-free Document Understanding)
- 특징: Detection 단계 없이 Transformer 기반으로 이미지에서 바로 정형 데이터(JSON 등)를 추출한다.- 장점: 복잡한 레이아웃의 영수증, 송장 처리에 탁월하다.
2. Nougat (Neural Optical Understanding for Academic Documents)
- Meta에서 발표한 모델로, 논문과 같은 복잡한 수식과 표가 포함된 문서를 마크다운(Markdown)으로 변환하는 데 특화되어 있다.
3. GOT-OCR (General OCR Theory):
- 2024~2025년경 기준 주목받는 모델로, $580M$ 파라미터 수준의 비전 인코더를 사용하여 일반적인 텍스트뿐만 아니라 수식, 차트, 기하학적 도형까지 통합적으로 인식한다.
4. MLLM (Multimodal Large Language Models):
- GPT-4o, Claude 3.5 Sonnet, Gemini 1.5 Pro 등 거대 모델이 OCR 성능에서 SOTA를 기록하고 있다. 
- 별도의 OCR 모듈 없이 이미지 입력만으로 텍스트 추출 및 의미 분석이 가능하다.

## 📍 2026년 주요 OCR 모델 및 솔루션 비교
| 분류 | 모델/서비스 명 | 주요 특징 및 아키텍처 | 주 사용처 (Best For) | 라이선스 / 비용 |
| :--- | :--- | :--- | :--- | :--- |
| **Open Source (SOTA)** | **GOT-OCR 2.0** | Unified Transformer 기반 (OCR-free). 텍스트, 수식, 차트 통합 인식. | 논문, 기술 문서, 복잡한 레이아웃 분석 | Apache 2.0 |
| | **PaddleOCR-VL** | Baidu 최신작. $0.9B$~$7B$ 파라미터. OmniDocBench 상위권. | 고성능 문서 파싱, 범용 OCR | Apache 2.0 |
| | **MinerU (Magic-PDF)** | PDF -> Markdown/JSON 변환 최적화. 수식/표 추출 강점. | RAG용 데이터 전처리, eBook 제작 | AGPL-3.0 |
| **Open Source (Light)** | **PaddleOCR v4** | 전통적 Two-stage (DBNet + SVTR). 극강의 추론 속도. | 엣지 디바이스, 실시간 번호판/상품 인식 | Apache 2.0 |
| | **Surya** | 최신 레이아웃 분석 및 행 단위 인식 모델. 다국어 지원 우수. | 다국어 고어 인식, 구조화된 텍스트 추출 | GPL-3.0 |
| **Commercial (API)** | **Azure Document Intelligence** | LayoutLM 기반 정교한 구조 파싱. 정형/반정형 양식 추출. | 기업용 송장, 신분증, 세무 서류 | 사용량 기반 과금 |
| | **Google Vertex AI (Doc AI)** | Gemini 1.5/2.0 기반. 자연어 쿼리로 데이터 추출 가능. | 비정형 문서 분석, 지능형 상담 자동화 | 사용량 기반 과금 |
| | **GPT-4o / Gemini Pro** | 초거대 멀티모달(VLM). 별도 학습 없이 제로샷 인식 탁월. | 데이터 라벨링 보조, 복잡한 맥락 이해 | Token 기반 과금 |