<h1 align="center">열전 소재 물성 시각화 대시보드</h1>

<p align="center">
  <b>온도에 따른 소재 특성을 데이터와 그래프로 탐색하는 Streamlit 대시보드</b>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3776AB?style=flat-square&amp;logo=python&amp;logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&amp;logo=pandas&amp;logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&amp;logo=numpy&amp;logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Streamlit-FF4B4B?style=flat-square&amp;logo=streamlit&amp;logoColor=white" alt="Streamlit" />
</p>

<p align="center">
  <a href="https://1107test.streamlit.app/"><b>대시보드 바로가기 ↗</b></a>
</p>

---

## 1. 프로젝트 소개

[Starrydata](https://www.starrydata.org/)의 열전 물성 데이터를 활용해, **선택한 소재 샘플의 온도별 특성을 그래프와 테이블로 확인하는 대시보드**입니다.

여러 물성에 나뉘어 있는 데이터를 공통 샘플 ID로 연결하고, 전기전도도·제벡계수·열전도도·열전 성능 지수(ZT)를 한 화면에서 살펴볼 수 있도록 구성했습니다. 샘플에 연결된 논문 DOI와 URL도 함께 제공합니다.

| 항목 | 내용 |
| :--- | :--- |
| 프로젝트 유형 | 소재 데이터 처리 및 시각화 웹 애플리케이션 |
| 개발자 | 도유정 |
| 데이터 출처 | Starrydata |
| 주요 관심 | 소재 데이터 전처리 · 샘플별 물성 탐색 · 시각화 |

### 시각화 대상

| 물성 | 그래프 표기 | 확인할 수 있는 내용 |
| :--- | :--- | :--- |
| 전기전도도 | Sigma / σ | 온도에 따른 전기전도도 변화 |
| 제벡계수 | Alpha / α | 온도에 따른 제벡계수 변화 |
| 열전도도 | Kappa / κ | 온도에 따른 열전도도 변화 |
| 열전 성능 지수 | ZT | 온도에 따른 열전 성능 지수 변화 |

---

## 2. 주요 기능

| 기능 | 구현 내용 |
| :--- | :--- |
| **데이터 처리 방식 선택** | 저장소의 기본 데이터 또는 사용자가 업로드한 CSV 선택 |
| **공통 샘플 추출** | 4가지 물성에 공통으로 존재하는 샘플 ID를 추출해 선택 목록 구성 |
| **샘플별 그래프** | 선택한 샘플의 온도별 물성을 2 × 2 그래프로 시각화 |
| **물성별 데이터 테이블** | 그래프에 사용되는 샘플별 데이터를 물성별로 조회 |
| **논문 정보 연결** | 샘플 ID와 연결된 논문의 DOI 및 URL 표시 |

### 화면 구성

- **Dashboard Overview:** 프로젝트 개요, 시각화 대상 물성, 데이터 출처 안내
- **Data Frames:** 기본 데이터 모드에서 선택한 샘플의 물성 데이터와 논문 정보 조회
- **Graphs:** 기본 데이터 모드에서 선택한 샘플의 4가지 물성 그래프 확인
- **파일 업로드 모드:** 열전 물성 CSV와 논문 정보 CSV를 입력해 샘플별 그래프·테이블·논문 정보 확인

---

## 3. 데이터와 처리 과정

### 입력 데이터

| 구분 | 주요 컬럼 | 역할 |
| :--- | :--- | :--- |
| 원본 열전 물성 CSV | `prop_x`, `prop_y`, `x`, `y`, `sample_id` | 축 정보, 물성 종류, 측정값 배열 및 샘플 식별자 |
| 논문 정보 CSV | `SID`, `DOI`, `URL` | 샘플에 연결되는 논문 정보 |
| 기본 모드용 물성별 CSV | `sample_id`, `temperature`, `tepvalue` | 샘플별 온도–물성 그래프 입력 |

### 기본 데이터 모드

1. 전기전도도·제벡계수·열전도도·ZT의 CSV를 각각 읽습니다.
2. 각 데이터의 `sample_id` 집합에서 **교집합**을 구합니다.
3. 사용자가 공통 샘플 ID를 선택하면 물성별 데이터를 필터링합니다.
4. 온도순으로 정렬한 데이터를 그래프로 표시하고, 샘플 ID로 논문 정보를 조회합니다.

### 파일 업로드 모드

1. 열전 물성 CSV와 논문 정보 CSV를 읽습니다.
2. 문자열 형태의 `x`, `y` 배열을 `ast.literal_eval`로 파싱합니다.
3. 열전 물성의 `sample_id`와 논문 정보의 `SID`를 기준으로 **left join**합니다.
4. 물성명 매핑을 적용해 4가지 물성을 모두 갖춘 샘플을 추출합니다.
5. 선택한 샘플의 배열 데이터를 온도–물성값 형태로 펼치고, 그래프와 테이블을 생성합니다.

### 물성명 및 값 처리

| 처리 항목 | 코드에 구현된 방식 |
| :--- | :--- |
| 전기전도도 | `Electrical conductivity` 사용, 또는 `Electrical resistivity`의 역수로 변환 |
| 제벡계수 | `Seebeck coefficient`, `thermopower`를 같은 물성으로 분류 |
| 열전도도 | `Thermal conductivity`, `total thermal conductivity`를 같은 물성으로 분류 |
| 역온도 축 | `prop_x`가 `Inverse temperature`이면 역수로 온도 변환 |
| 0의 역수 처리 | 역수 계산 대상 값이 0이면 `NaN` 처리 |
| 배열 데이터 전개 | `NumPy.concatenate`와 샘플 ID 반복을 활용해 행 단위 데이터 생성 |

---

## 4. 구현 내용

데이터를 읽는 단계부터 샘플 선택, 물성 그래프, 논문 정보 조회까지를 `app.py`에 구성했습니다.

| 구현 영역 | 세부 내용 | 관련 함수 |
| :--- | :--- | :--- |
| **CSV 로딩 및 파싱** | 필요한 컬럼을 읽고 문자열 배열을 Python 데이터로 변환 | `load_and_process_data`, `load_doi_data` |
| **데이터 연결** | 샘플 식별자로 물성 데이터와 논문 정보 병합 | `merge_thermoelectric_with_doi` |
| **샘플 필터링** | 물성별 샘플 집합의 교집합 계산 | `get_common_sample_ids`, `filter_samples_with_all_properties` |
| **기본 데이터 시각화** | 샘플별 온도 정렬 및 2 × 2 물성 그래프 표시 | `create_and_plot_graphs_filtered` |
| **업로드 데이터 시각화** | 물성명 매핑, 역수 변환, 배열 전개 및 그래프 생성 | `plot_TEP` |
| **대시보드 구성** | 사이드바, 탭, 업로드 입력, 데이터 테이블 및 DOI·URL 표시 | `main` |

---

## 5. 기술 스택 및 폴더 구조

### 기술 스택

| 기술 | 활용 |
| :--- | :--- |
| **Python** | 데이터 처리와 애플리케이션 로직 |
| **Pandas** | CSV 로딩, 필터링, 병합, 정렬 및 테이블 구성 |
| **NumPy** | 배열 결합과 수치 데이터 처리 |
| **Matplotlib** | 온도별 물성 그래프 및 서브플롯 생성 |
| **Streamlit** | 사이드바, 탭, 파일 업로드, 그래프·테이블 표시 |
| **ast** | CSV에 저장된 문자열 배열 파싱 · Python 표준 라이브러리 |

### 폴더 구조

```text
streamlit_2/
├── README.md
├── app.py                       # 대시보드 및 데이터 처리 로직
├── requirements.txt             # 사용 라이브러리
├── starrydata_curves_1.csv       # 원본 물성 곡선 데이터
├── starrydata_papers_1.csv       # 논문 정보 및 DOI·URL
├── df_combined_sigma.csv        # 기본 모드 전기전도도 데이터
├── df_alpha0.csv                # 기본 모드 제벡계수 데이터
├── df_kappa0.csv                # 기본 모드 열전도도 데이터
├── df_combined_ZT.csv           # 기본 모드 ZT 데이터
├── df_sigma0.csv                # 물성별 CSV
├── df_rho0.csv
├── df_PF0.csv
├── df_Z0.csv
└── df_zT0.csv
```
