
# 사용자 중심 AI 기반 금속 파단면 분석 시스템

금속 파단면 SEM 이미지를 기반으로 파괴 유형을 분류하고,
시각적 분석 근거와 관련 문헌을 제공하는 AI 기반 웹 분석 시스템입니다.

CNN, Grad-CAM++, 이미지 유사도 검색, LLM 및 RAG 기술을 활용하여
금속 파단면 분석을 지원하고, 사용자가 분석 결과와 근거를
종합적으로 확인할 수 있도록 구현하였습니다.

---

## 1. 프로젝트 개요

기존 금속 파단면 분석은 전문가의 지식과 경험에 의존하며,
이미지 관찰 및 관련 문헌 조사에 많은 시간이 소요됩니다.

본 프로젝트는 AI 기반 이미지 분석과 문헌 검색을 통해
분석 과정의 효율성을 높이고, 예측 결과에 대한 해석과
근거를 함께 제공하는 것을 목표로 합니다.

---

## 2. 주요 기능

### 2.1 파단면 이미지 분류

- CNN 기반 금속 파단면 이미지 분류
- 유형별 예측 확률 및 신뢰도 제공
- 패치 기반 이미지 분석
- Grad-CAM++ 결과를 고려한 최종 파괴 유형 결정

**분류 유형**

| 유형 | 영문명 |
| --- | --- |
| 취성 파괴 | Cleavage |
| 연성 파괴 | Ductile |
| 입계 파괴 | Intergranular |

### 2.2 Grad-CAM++ 시각화

- CNN 모델이 주목한 이미지 영역 시각화
- 주요 파괴 특징 영역의 윤곽선 표시
- 예측 결과에 대한 시각적 근거 제공

### 2.3 유사 이미지 검색

- ResNet18 기반 이미지 특징 추출
- 입력 이미지와 기존 파단면 이미지 간 유사도 계산
- 유사도 기준을 충족하는 상위 3개 이미지 제공

### 2.4 금속 조직 Phase 분할

- MiT-B0 인코더와 U-Net 기반 이미지 분할
- 금속 조직 내 구성상(Phase) 영역 분리 및 시각화

| 분할 대상 |
| --- |
| Al |
| Primary Si |
| Al3Ni |
| Eutectic Si |

### 2.5 LLM 기반 분석 및 보고서 생성

- 원본 이미지와 Grad-CAM++ 결과를 활용한 분석
- CNN 예측 결과 및 사용자 입력 정보 반영
- 파괴 특징과 분석 결과에 대한 설명 제공
- 추가 확인 사항 및 분석 한계 제시
- 근거 기반 분석 보고서 자동 생성

### 2.6 RAG 기반 지식 카드 검색

- ASM Handbook Vol.12 및 관련 연구 문헌 기반 지식 카드 구축
- bge-m3 임베딩 모델을 활용한 관련 지식 카드 검색
- 파괴 유형, 재질 및 SEM 촬영 정보에 따른 지식 카드 선택
- 보고서 내 참고 근거 및 지식 카드 ID 표시
- 근거 검증 규칙을 통한 보고서 내용 보완

### 2.7 관련 연구 논문 검색

- CNN 예측 유형과 LLM 생성 키워드 기반 검색
- OpenAlex API를 활용한 관련 연구 논문 제공
- 검색된 논문은 분석 보고서와 구분하여 별도의 참고 자료로 제공

### 2.8 분석 결과 저장 및 비교

- Firebase Firestore 기반 분석 결과 저장
- 기존 분석 기록 조회
- 복수의 파단면 분석 결과 비교
- LLM 기반 이미지 비교 분석

---

## 3. 기술 스택

| 구분 | 사용 기술 |
| --- | --- |
| Frontend | React, JavaScript, Tailwind CSS |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch |
| Classification | CNN, ConvNeXt, ASPP |
| Segmentation | MiT-B0, U-Net |
| Explainable AI | Grad-CAM++ |
| Image Retrieval | ResNet18 |
| LLM | Gemma, Ollama |
| Embedding | bge-m3 |
| Database | Firebase Firestore |
| External API | OpenAlex API |
| Development Environment | Anaconda, Google Colab, GitHub |

---

## 4. 시스템 분석 흐름

1. 사용자 이미지 업로드
2. 재질 및 SEM 촬영 정보 입력 (선택)
3. CNN 기반 파괴 유형 예측
4. Grad-CAM++ 기반 분석 영역 시각화
5. 유사 파단면 이미지 검색
6. LLM 기반 분석 결과 제공
7. 관련 지식 카드 및 연구 논문 검색
8. 근거 기반 분석 보고서 생성
9. 분석 결과 저장 및 비교

금속 조직 Phase 분할 기능은 파단면 분류와 별도의
이미지 분석 기능으로 제공됩니다.

---

## 5. 프로젝트 구조

```text
fracture_surface/
├── backend/
│   ├── main.py
│   ├── llm_service.py
│   ├── knowledge_cards.py
│   ├── report_rules.py
│   ├── knowledge/
│   │   └── fractography_cards.jsonl
│   ├── fractography_cnn_best1.pth
│   └── requirements.txt
│
├── frontend/
│   ├── src/
│   ├── public/
│   └── package.json
│
└── model/
    ├── train.py
    ├── predict.py
    └── Fractography/
```

### 주요 파일 설명

| 파일 | 설명 |
| --- | --- |
| main.py | Backend API 및 이미지 분석 처리 |
| llm_service.py | LLM 분석, 비교 및 보고서 생성 |
| knowledge_cards.py | 지식 카드 검색 및 선택 |
| report_rules.py | 보고서 근거 검증 및 내용 보완 |
| fractography_cards.jsonl | 문헌 기반 지식 카드 데이터 |
| train.py | 파단면 분류 모델 학습 |
| predict.py | 학습된 모델 기반 이미지 예측 |

---

## 6. 실행 환경

### 필수 프로그램

- [Anaconda](https://www.anaconda.com/download)
- [Node.js](https://nodejs.org/) (LTS 버전)
- [Ollama](https://ollama.com/)
- [Git](https://git-scm.com/) (선택)

### 권장 환경

- Python 3.10
- Windows 64-bit
- GPU 사용 권장 (모델 추론 및 LLM 실행)

---

## 7. 환경 구축

### 7.1 프로젝트 다운로드

```bash
git clone https://github.com/heyhyebin/grain-fracture-surface-analysis.git
cd grain-fracture-surface-analysis
```

Git을 사용하지 않는 경우 ZIP 파일을 다운로드한 후 압축을 해제합니다.

### 7.2 Backend 환경 구축

Anaconda Prompt에서 다음 명령어를 실행합니다.

```bash
cd fracture_surface/backend

conda create -n fanalysis python=3.10 -y
conda activate fanalysis
```

#### PyTorch 설치

CPU 환경:

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

GPU 환경 (CUDA 11.8 지원 버전):

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

GPU 환경에서는 사용 중인 GPU 및 CUDA 환경에 맞는
PyTorch 버전을 설치합니다.

#### 기타 패키지 설치

```bash
pip install -r requirements.txt
```

#### 모델 파일 설정

학습된 모델 파일(.pth)을 backend 폴더에 위치시킵니다.

모델 파일의 경로와 파일명은 `main.py`의
`MODEL_PATH` 설정과 일치해야 합니다.

#### 설치 확인

```bash
python -c "import torch, fastapi, ollama; print('OK')"
```

### 7.3 Frontend 환경 구축

프로젝트의 frontend 폴더로 이동합니다.

```bash
cd fracture_surface/frontend
npm install
```

### 7.4 Ollama 모델 설치

Ollama 설치 후 다음 명령어를 실행합니다.

```bash
ollama pull gemma4:e2b
ollama pull bge-m3
```

| 모델 | 용도 |
| --- | --- |
| gemma4:e2b | 이미지 분석 및 보고서 생성 |
| bge-m3 | 지식 카드 검색용 임베딩 |

사용할 LLM 모델은 `llm_service.py`의
`OLLAMA_MODEL` 설정과 일치해야 합니다.

GPU 및 메모리 환경에 따라 사용 모델을 변경할 수 있습니다.

설치된 모델은 다음 명령어로 확인할 수 있습니다.

```bash
ollama list
```

### 7.5 지식 카드 설정

지식 카드 데이터는 다음 경로에 위치합니다.

```text
backend/knowledge/fractography_cards.jsonl
```

지식 카드 임베딩은 최초 보고서 생성 시 구축되며,
`backend/knowledge/` 폴더에 저장됩니다.

임베딩을 사전에 생성하려면 backend 폴더에서
다음 명령어를 실행합니다.

```bash
python knowledge_cards.py
```

### 7.6 추가 환경 설정

- 분석 결과 저장 및 비교 기능 사용 시 Firebase 설정 필요
- Phase 분할 기능 사용 시 해당 모델의 추론 환경 및 API 연결 필요
- 외부 GPU 환경을 사용하는 경우 Backend API 주소 확인 필요

---

## 8. 프로젝트 실행

각 명령어는 별도의 터미널에서 실행합니다.

### Terminal 1 - Ollama

```bash
ollama serve
```

Ollama가 이미 백그라운드에서 실행 중인 경우 생략합니다.

### Terminal 2 - Backend

```bash
cd fracture_surface/backend
conda activate fanalysis
uvicorn main:app --reload
```

Backend 접속 주소:

http://127.0.0.1:8000

### Terminal 3 - Frontend

```bash
cd fracture_surface/frontend
npm start
```

Frontend 접속 주소:

http://localhost:3000

---

## 9. SEM 촬영 정보 입력

사용자는 이미지 업로드 시 다음 정보를 선택적으로
입력할 수 있습니다.

- 촬영 배율
- 스케일 바
- 촬영 위치
- 검출기 종류
- 세척 및 코팅 여부

입력된 정보는 LLM 분석 및 관련 지식 카드 검색에 활용됩니다.

배율 또는 스케일 바 정보가 없는 경우,
파괴 특징의 실제 크기 및 간격에 대한 정량적 판단을 제한합니다.

---

## 10. 오류 해결

| 오류 | 해결 방법 |
| --- | --- |
| conda: command not found | Anaconda Prompt 사용 및 설치 상태 확인 |
| npm: command not found | Node.js 설치 상태 확인 |
| ModuleNotFoundError | 가상환경 활성화 및 requirements.txt 설치 |
| CORS error | Backend 실행 상태, API 주소 및 CORS 설정 확인 |
| Cannot find module | frontend 폴더에서 npm install 실행 |
| 모델 파일 경로 오류 | 모델 파일 위치 및 MODEL_PATH 확인 |
| Ollama connection refused | Ollama 실행 상태 확인 |
| Ollama 모델 오류 | 설치된 모델명과 OLLAMA_MODEL 설정 확인 |

---

## 11. 시스템 한계 및 향후 개선 방향

- 촬영 배율 및 이미지 품질에 따른 분류 성능 차이
- 여러 파괴 특징이 혼재된 이미지의 분류 한계
- 다양한 금속 재질 및 외부 데이터에 대한 추가 검증 필요
- LLM 생성 결과에 대한 지속적인 근거 검증 필요
- 분석 속도 및 사용자 편의성 개선

본 시스템은 금속 파단면 분석을 지원하기 위한 연구용 시스템이며,
최종 파손 원인 판단을 위해서는 전문가의 검토와 추가적인
재료 및 실험 정보가 필요합니다.
