# slm-memory-util

[KnowAct](https://anonymous.4open.science/r/KnowAct_Benchmark-5BEB/)와 [MPT](https://anonymous.4open.science/r/MPT-4051/)(arXiv:2604.17886) 두 벤치마크로 실험합니다. 모든 코드는 Docker 컨테이너 안에서 실행합니다.

| 명령 | 데이터 | 내용 | 자원 |
|---|---|---|---|
| `exp1` | KnowAct | BM25와 bge-m3가 oracle 청크(선호 단서가 담긴 청크)를 담으려면 몇 개를 가져와야 하는가 | GPU 1대 |
| `exp2-slm` | KnowAct | oracle 청크를 컨텍스트에 줬을 때 Qwen3-1.7B의 성능 | GPU 여러 대, judge API(gpt-5.1) |
| `exp3-slm` | KnowAct | Act만. oracle 청크를 준 상태에서 선호를 더 잘 쓰게 하는 방법 4가지 비교 (9절) | GPU 여러 대, judge API |
| `exp1-mpt` | MPT | 위 검색 실험. 단위는 과거 세션, oracle 세션은 여러 개 | GPU 1대 |
| `exp2-slm-mpt` | MPT | oracle 세션을 줬을 때 Qwen3-1.7B의 도구 호출 성능 | GPU 여러 대, **API 불필요** |

## 1. 준비

서버에 필요한 것은 Docker와 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html)입니다. Python과 패키지는 이미지 안에 설치됩니다. 이미지의 torch는 CUDA 11.8 빌드이며 CUDA 11.x 드라이버(450.80 이상)에서 동작합니다.

모든 결과물은 저장소 루트 기준 `../../data/sungjin/`에 저장됩니다. **`../../data`가 있는 위치에 clone하세요.** 예를 들어 데이터 폴더가 `/workspace/data`라면 저장소는 `/workspace/<임의 폴더>/slm-memory-util`에 둡니다.

```bash
git clone <repo-url> slm-memory-util
cd slm-memory-util
cp .env.example .env
vi .env          # OPENAI_API_KEY 입력, GPU/CPU 확인
```

`.env`는 Linux 줄바꿈(LF)이어야 합니다. Windows에서 만든 파일이면 `sed -i 's/\r$//' .env`를 실행하세요.

## 2. 실행

### 한 번에 실행

```bash
LIMIT=5 bash run_all.sh   # 시험 실행: 테스트 5개씩 (.env의 RUN_NAME을 trial로 바꾸고)
bash run_all.sh           # 본 실행 (RUN_NAME을 되돌린 뒤)
bash run.sh status        # 진행 상황 (자세한 방법은 아래 '진행 상황 확인')
```

`run_all.sh`는 다음을 순서대로 수행합니다. 어느 단계든 실패하면 거기서 멈춥니다.

1. 이미지 빌드
2. GPU 인식, 메모리, 저장 경로 확인
3. judge 모델 1회 호출 (키 오류나 지원 종료 모델을 미리 확인)
4. 데이터와 모델 다운로드. 끝날 때까지 기다립니다 (처음에는 약 30분)
5. 네 실험을 동시에 시작

4단계까지는 터미널을 유지해야 합니다. SSH가 끊길 수 있으면 `tmux`나 `screen`에서 실행하세요. 실험이 시작된 뒤에는 터미널을 닫아도 됩니다. 다시 실행해도 완료된 작업은 건너뛰고, 실행 중인 실험은 그대로 둡니다. 시험 실행의 컨테이너가 아직 돌고 있으면 끝난 뒤에 본 실행을 시작하세요.

네 실험은 같은 GPU를 쓰므로 **하나씩 차례로** 실행합니다. 오래 걸리니 `nohup bash run_all.sh > run_all.out &`로 띄우세요. GPU를 나눠 동시에 돌리려면 `GPUS=2,3 bash run.sh exp2-slm`처럼 실험마다 지정합니다.

### 하나씩 실행

```bash
bash run.sh build
bash run.sh test          # 복구 로직과 지표 테스트 (GPU, API 불필요)
bash run.sh check
bash run.sh judge-check
bash run.sh setup         # 끝날 때까지 bash run.sh status로 확인
bash run.sh exp1          # exp1-mpt, exp2-slm, exp2-slm-mpt
```

### 컨테이너 이름

| 컨테이너 | 내용 |
|---|---|
| `sungjin_setup` | 데이터와 모델 다운로드 |
| `sungjin_exp1`, `sungjin_exp1-mpt` | 검색 실험 (KnowAct, MPT) |
| `sungjin_exp2-slm`, `sungjin_exp2-slm-mpt` | SLM 실험 (KnowAct, MPT) |
| `sungjin_test`, `sungjin_check`, `sungjin_judge-check`, `sungjin_analyze` | 잠깐 실행되고 삭제됨 |

아래 명령의 `<이름>`은 `sungjin_`을 뺀 부분입니다(예: `exp2-slm`).

### 진행 상황 확인

```bash
bash run.sh status              # 실행 중인 실험(없으면 마지막에 시작한 것)의 상태, 진행률, 최근 로그
bash run.sh logs exp2-slm       # 로그 실시간 보기 (Ctrl+C로 빠져나와도 실험은 계속됨)
bash run.sh analyze             # 지금까지의 결과로 지표 계산 (실행 중에도 가능)

docker ps -a -f name=sungjin_   # 컨테이너 목록과 종료 코드
docker stats                    # 컨테이너별 CPU, 메모리 사용량
nvidia-smi                      # GPU 사용률과 메모리
```

**`docker logs`는 아무것도 보여주지 않습니다.** 로그는 파일로만 남깁니다.

```bash
ls ../../data/sungjin/results/<RUN_NAME>/logs/
tail -f ../../data/sungjin/results/<RUN_NAME>/logs/exp2-slm.log
cat ../../data/sungjin/results/<RUN_NAME>/*/errors.jsonl    # 실패한 항목
```

컨테이너 상태의 `Exited (코드)`는 다음을 뜻합니다.

| 코드 | 의미 | 조치 |
|---|---|---|
| 0 | 정상 완료 | 없음 |
| 78 | 재시도해도 안 되는 오류 (API 키, 지원 종료 모델, 설정 불일치, 파일 없음) | 로그의 `FATAL` 확인 후 고치고 다시 실행 |
| 137, 143 | 강제 종료 또는 `docker stop` | 다시 실행하면 이어짐 |
| 그 외 | 연속 재시작 한도 초과 | 로그와 `errors.jsonl` 확인 |

### 중단과 재개

```bash
bash run.sh stop exp2-slm       # 하나 중단
bash run.sh stop all            # 이 프로젝트의 컨테이너 모두 중단
bash run.sh exp2-slm            # 중단한 지점부터 이어서 실행
bash run_all.sh                 # 전부 이어서 실행
```

- 직접 하려면 `docker stop sungjin_exp2-slm`을 씁니다. 응답이 없으면 `docker kill sungjin_exp2-slm`을 씁니다. 둘 다 저장된 결과는 남습니다.
- **컨테이너 안이나 `nvidia-smi`에 보이는 프로세스를 `kill`하지 마세요.** 자동 복구가 다시 띄웁니다. 멈추려면 컨테이너를 중단하세요.
- `run_all.sh`가 다운로드를 기다리는 중에 Ctrl+C를 눌러도 `sungjin_setup`은 계속 돕니다. `bash run.sh stop setup`으로 멈춥니다.
- 서버가 재부팅되면 컨테이너는 자동으로 다시 시작하지 않습니다. 같은 명령을 다시 실행하세요.
- 처음부터 다시 하려면 결과를 지우지 말고 `.env`의 `RUN_NAME`을 새 이름으로 바꾸세요.

## 3. GPU와 CPU 지정

`.env`의 두 항목을 모든 실험이 함께 씁니다.

```
GPUS=6,7   # nvidia-smi 순서의 0~7
CPUS=2     # 컨테이너당 코어 상한 (docker --cpus)
```

`exp2-*`, `exp3-slm` ~ `exp8-slm`은 GPU당 worker 1개를 띄우고, `exp1*`과 `exp2-slm-memorycode`는 첫 번째 GPU만 씁니다. 한 번만 바꾸려면 `GPUS=4 CPUS=4 bash run.sh exp1`처럼 앞에 붙입니다. 같은 GPU를 쓰는 실험은 동시에 돌리지 마세요. `setup`, `test`, `analyze`는 CPU 2개입니다.

예전 `.env`를 쓰고 있다면 `EXP*_GPUS`, `EXP*_CPUS`를 지우고 위 두 줄을 넣어야 합니다.

## 4. 저장 위치

```
../../data/sungjin/
  dataset/                 # KnowAct 데이터
  mpt/                     # MPT 원본과 전처리 결과(processed.json)
  models/                  # bge-m3, Qwen3-1.7B
  hf_cache/                # Hugging Face 캐시
  results/<RUN_NAME>/
    logs/<이름>.log         # 실행 로그
    exp1/
      ranks.jsonl          # 쿼리×검색기별 순위, 점수, top-10, 필요 토큰
      summary.csv          # Recall@k, MRR, nDCG@10, 필요한 k와 토큰
      recall_curve.csv     # 모든 k의 recall
    exp2_<모델>/
      gen/*.jsonl          # 응답, thinking, 토큰 수, 종료 이유, 지연 시간, GPU
      judge.jsonl          # 판정, 이유, 원문, 토큰
      metrics.csv          # Know, Act, 2×2, MUR, Action Gap, Prior Guess
      items.csv            # 테스트×조건별 판정 (추가 분석용)
      generation_stats.csv # 잘림 비율, 토큰, 지연 시간
    exp3_act_<모델>/         # gen/(메모와 답변), judge.jsonl, metrics.csv, differences.csv, items.csv, generation_stats.csv
    exp7_notes_<모델>/       # check.csv(판정기 검증), note_judge.jsonl, notes_stated.csv
    exp7_diag_<모델>/        # exp3와 같은 파일 + history_use.csv
    exp8_sft_<모델>/         # adapters/, train/(학습 진행), exp3와 같은 파일, note_judge.jsonl, notes_stated.csv
    exp1_mpt/                # exp1과 같은 파일
    exp2_mpt_<모델>/         # gen/, metrics.csv(O/IMP/EXP-F1), items.csv, generation_stats.csv
    exp*/config.json       # 실험 설정과 git commit
    exp*/errors.jsonl      # 실패 기록
    exp*/status.json       # 진행률
```

컨테이너는 루트 파일시스템이 읽기 전용이고 이 폴더만 쓸 수 있습니다. 임시 파일은 메모리(`/tmp` tmpfs)에만 생깁니다.

예외로 **Docker 이미지 자체**는 Docker 데몬의 저장 폴더(기본 `/var/lib/docker`)에 저장됩니다. 이 위치는 서버의 Docker 설정이라 이 저장소에서 바꿀 수 없습니다.

## 5. 자가 복구와 이어하기

| 상황 | 동작 |
|---|---|
| 항목 하나 실패 | `errors.jsonl`에 기록하고 다음 pass에서 재시도 (`MAX_PASSES`) |
| API 429, 5xx, timeout | 지수 백오프로 재시도 |
| 키 오류, 잔액 부족, 모델 없음 | 즉시 중단, 재시작 안 함. 로그의 `FATAL` 확인 |
| CUDA OOM | 배치를 절반으로 줄여 재시도 |
| GPU worker 종료 또는 멈춤 | 남은 작업을 다른 GPU에 재분배 (`WORKER_STALL_SEC`) |
| 프로세스 종료 | 남은 worker를 정리하고 컨테이너 안에서 자동 재시작. 연속 `MAX_RESTARTS`회 실패하면 중단 (2시간 넘게 돈 뒤의 종료는 다시 1회부터) |
| 검색 실험 멈춤 | `WORKER_STALL_SEC` 동안 진행이 없으면 종료 후 재시작 |
| 서버 재부팅, 수동 중단 | 같은 명령을 다시 실행하면 이어서 진행 |

저장된 항목은 다시 실행하지 않습니다. 모델, 생성 파라미터, judge, 프롬프트가 이전 실행과 다르면 이어하기를 거부합니다. 설정을 바꾸려면 새 `RUN_NAME`을 쓰세요.

## 6. 실험 설정

- **데이터:** 페르소나 50명, 테스트 쌍 1,000개, expression 3종(explicit, incidental, inferential)
- **exp1 순위:** 동점인 청크는 모두 oracle보다 먼저 가져온다고 계산합니다. BM25는 질문과 언어가 다른 청크에서 0점 동점이 많습니다. oracle에 유리한 순위는 `rank_optimistic`에 함께 기록합니다.
- **exp2 조건:** oracle 청크를 대화 히스토리로 준 3종(explicit, incidental, inferential). 메모리 없는 기준선(zero)은 실행하지 않습니다.
- **exp2 판정:** Know는 공식 judge 프롬프트를 씁니다. Act는 응답 하나만 보고 선호 반영 여부를 판정합니다.
- **SLM 생성:** thinking 켬, 모델 기본 샘플링(temperature 0.6, top_p 0.95, top_k 20), seed 고정
- **지표의 `_lo`, `_hi`:** 페르소나 단위 bootstrap 95% 신뢰구간

### 공식 저장소와 다른 점

논문 수치와 직접 비교하지 마세요.

- 공식 Act 판정은 zero-memory 응답과 비교하지만, 여기서는 zero를 실행하지 않아 응답 하나만 판정합니다. 판정이 더 관대해질 수 있습니다.
- 공식 코드는 temperature 0으로 생성합니다. 여기서는 SLM을 샘플링으로 생성합니다.
- judge는 gpt-5.1(reasoning effort `none`, temperature 0, flex)입니다. 공식 judge인 gpt-5는 지원이 종료됐습니다.
- 공식 oracle test는 선호 문장만 줍니다. 여기서는 oracle 청크 전체를 줍니다.
- SLM의 답이 비면(thinking이 `MAX_NEW_TOKENS`에서 잘리면) fail 처리합니다. 비율은 `generation_stats.csv`의 `truncated`에서 확인합니다.
- GPU 배정이나 배치 크기가 달라지면 SLM의 샘플이 달라질 수 있습니다.

## 7. MPT 실험

`prepare_mpt.py`(`setup`에 포함)가 논문 공개 저장소에서 데이터를 받아 인스턴스 4,695개를 정리합니다.

- **검색·컨텍스트 단위:** 과거 세션 1개(대화 + 그 세션에서 실행한 API 호출). `MPT_INCLUDE_CALLS=0`이면 대화만 씁니다.
- **oracle 세션:** 정답 호출 `(함수, 인자, 값)`을 실행한 세션과, 그 값이 속한 선호 그룹의 근거 세션을 합칩니다. Transfer는 정답 값이 과거에 없어 선호 근거 세션만 해당합니다.
- **exp1-mpt 지표:** `R@k`, `k@q%`, `rank`는 **모든** oracle 세션이 담기는 기준이고, `hit@k`, `k_first@q%`, MRR은 **첫** oracle 세션 기준입니다. `recall@k`는 top-k에 담긴 oracle 비율입니다.
- **exp2-slm-mpt 채점:** 도구 호출을 파싱해 정답과 비교합니다. O-F1(전체 인자), IMP-F1(말하지 않은 인자), EXP-F1(말한 인자)이며 판정 모델을 쓰지 않습니다.
- **프롬프트:** 도구 호출용 템플릿 하나를 쓰고 메모리 칸에 oracle 세션을 넣습니다. 논문 Figure 14의 프롬프트와는 다릅니다.
- **라이선스:** MPT 데이터는 CC BY-NC-SA 4.0입니다. 저장소에 포함하지 않습니다.

### LongMemEval 다운로드

아직 실험에는 연결하지 않았고, `setup`에도 포함되지 않습니다. `bash run.sh build` 후 실행합니다. 저장 위치는 `longmemeval/`입니다.

```bash
docker run --rm --user "$(id -u):$(id -g)" --env-file .env -v "$(realpath ../../data/sungjin):/data" \
  --entrypoint python knowact fetch_longmemeval.py          # oracle, s (약 290MB). m(2.7GB)은 인자로 지정
```

## 8. MemoryCode 검색 실험

[MemoryCode](https://github.com/Cohere-Labs-Community/MemoryCode)(arXiv:2502.13791)로 `exp1`과 같은 검색 실험(BM25, bge-m3, 동점은 oracle에 불리하게)을 합니다. 생성과 judge는 없습니다.

```bash
bash run.sh build
bash run.sh setup              # fetch_memorycode.py가 고정 커밋의 데이터를 memorycode/에 받습니다
bash run.sh exp1-memorycode    # 결과: results/<RUN_NAME>/exp1_memorycode/
```

- `.env`의 `GPUS` 중 첫 번째 GPU를 씁니다(3절). `run_all.sh`에는 포함하지 않았습니다.
- **검색 단위:** 세션 1개. **쿼리:** 마지막 세션의 `history_eval_query`(대화 360개, 쿼리 4,182개).
- **oracle 세션:** 각 코딩 지시의 최신 버전이 나온 세션. 데이터에 oracle 필드가 없어 `instructions`에서 계산하며, 채점 정답(`history_regex`)과 다르면 중단합니다. 쿼리별이 아니라 대화별이라, 필요한 세션의 상한입니다.
- **지표:** `exp1-mpt`와 같습니다. `history`는 short(ID 210 이하) / long, `instructions`는 지시 갱신 여부입니다. 토큰 수는 글자 수/4 추정입니다.

### oracle 컨텍스트 실험 (short)

**oracle은 각 코딩 지시의 최신 버전 문장입니다.** 조건 2개를 돌립니다.

- `instruction`: 최신 지시 문장만 넣습니다(대화 없음). 사용자 프롬프트는 공식 instruction 설정의 것에 지시를 `, `로 이어 붙입니다.
- `session`: 그 지시가 나온 세션 전체를 넣습니다(잡담과 filler 포함). 두 조건의 차이가 세션 속 잡음의 영향입니다.

```bash
bash run.sh build
bash run.sh exp2-slm-memorycode    # 결과: results/<RUN_NAME>/exp2_memorycode_<모델>/
```

- **대상:** short 대화(ID 210 이하) 210개, 코딩 쿼리 737개 × 조건 2 = 생성 1,474건. GPU 1대를 씁니다. **API와 judge는 쓰지 않습니다.**
- **설정:** 모델, 생성 파라미터, seed는 `exp2-slm`과 같습니다. `session`의 프롬프트는 공식 history 프롬프트이고, 히스토리 대신 oracle 세션만 넣습니다. zero 기준선은 없습니다.
- **채점:** 공식 정규식 규칙(`memorycode_objects.py`는 공식 파일 복사본, Apache-2.0). `score`는 적용되는 규칙 중 지킨 비율, `all_rules`는 모두 지킨 비율, `official_score`는 공식 스크립트의 집계 방식입니다. 적용되는 규칙이 없는 쿼리는 빠집니다.
- **공식과 다른 점:** `instruction`은 공식처럼 지시 1개씩이 아니라 대화의 최신 지시 전부를 한 번에 넣고, system 프롬프트는 `session`과 같은 것을 씁니다. 빈 응답(thinking이 잘린 경우 포함)은 0점입니다. 공식 스크립트는 대부분의 규칙을 제외합니다.

## 9. Act 개선 실험 (exp3)

`exp2-slm`의 Act 실패는 대부분 단서를 떠올리지 않거나(A) 선호로 추론하지 못해서(B) 생깁니다. 이를 줄이는 방법 4가지를 비교합니다. 모든 조건에 oracle 청크를 대화 히스토리로 그대로 주고, system 프롬프트만 바꿉니다.

| 방법 | `exp2`의 Act에 더하는 것 | 알 수 있는 것 |
|---|---|---|
| `hint` | "이전 대화를 참고하라"는 지시 | 지시만으로 해결되는 몫 |
| `recall` | `hint` + 모델이 **청크와 현재 요청**을 보고 쓴 메모 | 답변 시점에 단계를 나누는 효과 |
| `extract` | `hint` + 모델이 **청크만** 보고 쓴 메모 | 저장 시점에 미리 추론하는 효과 |
| `gold` | `hint` + 정답 선호 문장 | 추론이 완벽할 때의 성능 |

서버에서 실행하는 순서입니다. `.env`와 `exp2-slm`의 결과가 이미 있다고 가정합니다.

```bash
git pull
grep -E '^(RUN_NAME|GPUS|CPUS)=' .env
bash run.sh build
bash run.sh test
bash run.sh check
bash run.sh judge-check

LIMIT=5 bash run.sh exp3-slm    # 시험 실행: 메모 30건, 답변 60건
bash run.sh logs exp3-slm       # "== finished"가 나오면 Ctrl+C
bash run.sh exp3-slm            # 본 실행. 시험 실행분은 이어서 씁니다
bash run.sh status
```

시험 실행 뒤에는 메모를 눈으로 확인하세요. 비어 있거나, 요청에 대한 답을 적었거나, `length`로 잘렸다면 본 실행 전에 프롬프트를 고쳐야 합니다. 프롬프트를 고치면 `RUN_NAME`을 그대로 둔 채 `exp3_act_<모델>/` 폴더를 다른 이름으로 옮기고 다시 시작합니다.

```bash
python3 - ../../data/sungjin/results/run1/exp3_act_Qwen3-1.7B <<'EOF'
import glob, json, sys
for p in glob.glob(sys.argv[1] + "/gen/*.jsonl"):
    for r in map(json.loads, open(p, encoding="utf-8")):
        if r["task"].endswith("_note"):
            print("##", r["test_id"], r["cond"], r["task"], r["finish_reason"], r["output_tokens"])
            print(r["response"][:600])
EOF
```

결과는 `results/<RUN_NAME>/exp3_act_<모델>/`에 쌓입니다.

- **`RUN_NAME`은 `exp2-slm`을 돌린 것과 같게 두세요.** 결과 폴더가 달라 섞이지 않고, 아무 도움도 주지 않은 기준선(`exp2`)을 거기서 읽어 비교합니다. 모델, 생성 설정, judge가 다르거나 결과가 없으면 기준선 없이 계산합니다.
- **GPU:** `.env`의 `GPUS`(3절). `run_all.sh`에는 포함하지 않았습니다.
- **분량:** 메모 6,000건을 먼저 만들고 답변 12,000건을 생성한 뒤, 답변만 판정합니다(API 12,000회). `exp2-slm` 속도로 추정하면 GPU 2대로 약 12시간입니다.
- **메모와 답변은 별도 호출입니다.** judge에는 답변만 보이므로, 메모에 선호를 적은 것만으로 통과하지는 않습니다. 메모는 `gen/`에 `recall_note`, `extract_note`로 남습니다.
- **`metrics.csv`:** 방법별 Act 통과율. **`differences.csv`:** 같은 테스트끼리 비교한 차이와 신뢰구간(`hint`−`exp2`, `extract`−`recall`, `gold`−`extract` 등). `gained`와 `lost`는 새로 통과한 수와 새로 실패한 수입니다.
- **한계:** `gold`의 메모는 judge가 보는 선호 문장과 같으므로 상한으로만 해석하세요. 메모리 없는 기준선(zero)은 없습니다.

## 10. 메모 개선 실험 (exp4)

exp3에서 간접 표현(inferential, incidental)은 메모에 선호가 적히지 않는 것이 가장 큰 문제였고, 정답 선호를 줘도 25~30%가 실패했습니다. 이 두 표현만 대상으로 세 가지를 비교합니다. 입력은 exp3의 `hint`(oracle 청크 + 지시)에 아래를 더한 것입니다.

| 방법 | 더하는 것 | 비교 대상 | 알 수 있는 것 |
|---|---|---|---|
| `cue` | 대화의 구체적 단서마다 뜻하는 사실을 쓰게 한 메모 (청크만 봄) | exp3 `extract` | 메모 프롬프트의 효과 |
| `cue_big` | 같은 프롬프트, 메모만 `NOTE_MODEL`이 작성 | `cue` | 1.7B의 추론 능력이 한계인지 |
| `gold_apply` | 정답 선호 + 항목별로 반영 여부를 정하라는 지시 | exp3 `gold` | 활용 단계의 개선 폭 |

답변은 항상 `SLM_MODEL`(Qwen3-1.7B)이 씁니다.

### 서버에서 실행

**1. `.env` 확인과 추가.** `RUN_NAME`은 exp3 결과가 있는 이름이어야 합니다. exp3를 `run2`로 돌렸다면 `run2`입니다. 다르면 `exp4-slm`이 경고를 내고 비교 기준 없이 계산합니다.

```bash
git pull
nvidia-smi --query-gpu=index,name,memory.total,memory.used --format=csv   # 빈 GPU와 메모리 확인
grep -E '^(RUN_NAME|NOTE_MODEL|GPUS|CPUS)=' .env
```

`.env`에 아래 줄이 없으면 추가합니다. GPU 번호는 빈 것으로 바꾸세요.

```
NOTE_MODEL=Qwen/Qwen3-8B
GPUS=6,7
CPUS=2
```

`Qwen3-8B`는 가중치만 약 16GB라 **24GB GPU를 권장**합니다. GPU가 그보다 작으면 `NOTE_MODEL=Qwen/Qwen3-4B`로 바꾸세요.

**2. 이미지 빌드, 모델 다운로드, 점검.**

```bash
bash run.sh build
bash run.sh test
bash run.sh models          # NOTE_MODEL 다운로드 (.env의 HF_TOKEN 사용, 이미 받은 모델은 건너뜀)
bash run.sh logs models     # "== finished"가 나오면 Ctrl+C
bash run.sh judge-check
```

**3. 시험 실행 후 메모 확인.**

```bash
LIMIT=5 bash run.sh exp4-slm
bash run.sh logs exp4-slm   # "== finished"가 나오면 Ctrl+C
grep -h '_note"' ../../data/sungjin/results/run2/exp4_notes_Qwen3-1.7B/gen/*.jsonl | head -6
```

메모(`response`)가 비어 있거나, `finish_reason`이 `length`이거나, `"단서" -> 사실` 형식이 아니면 본 실행 전에 확인하세요.

**4. 본 실행.** 시험 실행분은 이어서 씁니다.

```bash
bash run.sh exp4-slm
bash run.sh status
bash run.sh stop exp4-slm   # 중단할 때만. 다시 실행하면 이어집니다
```

### 결과

`results/<RUN_NAME>/exp4_notes_<모델>/`의 `metrics.csv`(방법별 통과율)와 `differences.csv`(`cue`−`extract`, `cue_big`−`cue`, `gold_apply`−`gold` 등)를 보세요. 비교 기준 `hint`, `extract`, `gold`는 같은 `RUN_NAME`의 `exp3_act_<모델>/`에서 읽습니다. 설정이 다르거나 결과가 없으면 빠집니다.

- **분량:** 메모 4,000건 + 답변 6,000건, 판정 API 6,000회. 1.7B가 만드는 8,000건은 exp3 속도로 GPU 2대에서 약 5시간입니다. 8B 메모 2,000건의 시간은 시험 실행의 `latency`로 가늠하세요.
- **CUDA OOM:** 배치를 자동으로 절반씩 줄입니다. 모델을 올리지도 못하면 더 작은 `NOTE_MODEL`을 쓰거나 빈 GPU를 지정하세요.
- **설정 변경:** `NOTE_MODEL`이나 프롬프트를 바꾸면 `exp4_notes_<모델>/` 폴더를 다른 이름으로 옮기고 다시 시작해야 합니다.
- **한계:** `cue` 프롬프트는 같은 테스트셋의 exp3 실패를 보고 만들었으므로, 향상 폭이 새 데이터에서보다 클 수 있습니다.

## 11. Planning 실험 (exp5)

`FAILURE_ANALYSIS.md`의 P1(답하기 전에 추론해야 한다는 것을 모름)을 검증합니다. 별도 호출 없이, **답하는 그 호출 안에서** "먼저 정리한 뒤 답하라"고 지시하는 `plan` 조건이 핵심입니다. `plan`은 `### Answer` 줄 뒤의 최종 답만 채점합니다.

| 명령 | 데이터 | 새로 돌리는 조건 | 기준선(읽기만 함) |
|---|---|---|---|
| `exp5-slm` | KnowAct Act, 표현 3종 | `plan` | `exp3_act_<모델>/`의 `hint`, `recall`, `extract`, `gold` |
| `exp5-slm-transfer` | MPT Preference Transfer 1,376개 | `plan`, `note`, `gold` | `exp2_mpt_<모델>/` (`hint`) |

- `note`: oracle 세션만 보고 쓴 메모(exp3의 `extract`와 같은 프롬프트)를 줍니다.
- `gold`: 정답 호출의 근거가 되는 선호 그룹 **이름**을 줍니다. 슬롯 값은 들어가지 않습니다.
- MPT는 기존 프롬프트에 "memory가 뒷받침하면 생략된 인자도 채우라"는 지시가 있어서, `exp2-slm-mpt` 결과를 `hint`로 씁니다.

**`RUN_NAME`은 기준선을 돌린 것과 같아야 합니다.** 두 기준선의 `RUN_NAME`이 다를 수 있으므로 명령마다 `.env`를 확인하세요. 기준선이 없으면 시작할 때 경고가 나옵니다.

```bash
git pull
bash run.sh build
bash run.sh test
bash run.sh setup               # MPT의 processed.json에 선호 그룹 이름을 추가합니다. 다운로드는 다시 하지 않습니다
bash run.sh logs setup          # "preference groups:"와 누출 건수를 확인

LIMIT=5 bash run.sh exp5-slm            # 시험 실행: 답변 15건
LIMIT=5 bash run.sh exp5-slm-transfer   # 시험 실행: 메모 5건, 답변 15건 (GPU가 겹치면 끝난 뒤에)
bash run.sh exp5-slm
bash run.sh exp5-slm-transfer
```

**exp4가 끝난 뒤 자동으로 이어서 실행하기.** 빌드, 테스트, judge 확인, setup을 먼저 마친 다음 `exp4-slm`이 끝나기를 기다렸다가 두 실험을 차례로 돌립니다.

```bash
nohup bash run_exp5.sh > run_exp5.out 2>&1 &
tail -f run_exp5.out     # "READY"가 나오면 Ctrl+C 후 접속을 끊어도 됩니다
```

기준선의 `RUN_NAME`은 `PLAN_RUN`(기본 `run2`)과 `TRANSFER_RUN`(기본 `run1`)으로 바꿉니다. `.env`는 고치지 않아도 됩니다. exp4를 `stop`으로 멈춰도 끝난 것으로 보고 exp5를 시작합니다. 직접 실행할 때도 `RUN_NAME=run1 bash run.sh exp5-slm-transfer`처럼 한 번만 바꿀 수 있습니다.

- **setup 로그:** `preference groups:`의 이름이 선호를 설명하는지, `instances whose group names contain an implicit gold value`가 0에 가까운지 보세요. 아니면 `gold`를 해석할 수 없습니다.
- **시험 실행:** `gen/`의 `plan` 응답이 `### Notes`와 정리 목록, `### Answer` 순서인지 확인하세요. KnowAct는 로그의 `without notes`(`no_answer_line.csv`의 `no_notes`)로도, Transfer는 로그의 `plan responses without notes`로 봅니다. 이 비율이 높으면 `plan` 조건이 성립하지 않아 `hint`와 비교할 수 없습니다. KnowAct에서는 `### Answer` 줄이 없으면 실패로 처리합니다.
- **프롬프트 변경(2026-12-31):** 이전 `plan`은 거의 모든 응답이 목록 없이 `### Answer`로 시작해 다시 돌려야 합니다. 설정이 달라 같은 폴더에는 이어 쓸 수 없으므로, 이전 결과를 `RUN_NAME` 밖으로 옮긴 뒤 실행합니다(`note`, `gold`도 함께 다시 생성합니다).

```bash
# 결과 폴더는 docker를 통해서만 옮길 수 있습니다. run1은 각 실험을 돌린 RUN_NAME으로 바꾸세요.
docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/../../data/sungjin:/data" --entrypoint sh knowact -c \
  'cd /data/results && mkdir -p old_exp5 && mv run1/exp5_plan_* run1/exp5_transfer_* old_exp5/'
```
- **분량:** KnowAct는 답변 3,000건과 판정 API 3,000회. Transfer는 메모 1,376건과 답변 4,128건이며 API를 쓰지 않습니다.
- **결과:** `results/<RUN_NAME>/exp5_plan_<모델>/`, `exp5_transfer_<모델>/`의 `metrics.csv`와 `differences.csv`. P1은 `plan` − `hint`, P2는 `gold` − `note`로 판정합니다.

## 12. 큰 모델 plan·추출 + 1.7B 답변 실험 (exp6)

KnowAct Act에서 `PLANNER_MODEL`(Qwen3-32B)이 무엇을 찾을지 계획하고 선호를 추출한 뒤, `SLM_MODEL`(Qwen3-1.7B)은 마지막 답변만 씁니다.

| 단계 | 모델 | 보는 것 | `gen/`의 task |
|---|---|---|---|
| 1. plan | 32B | 요청만 | `planner_note` (테스트당 1회) |
| 2. 선호 추출 | 32B | 청크 + 요청 + plan | `plan_big_note` |
| 3. 답변 | 1.7B | 청크 + exp3 `hint` 지시 + 추출 결과 | `plan_big` |

plan의 효과를 따로 보려고, plan 없이 32B가 청크와 요청만 보고 추출하는 `recall_big`도 함께 돌립니다.

**32B는 batch 없이 GPU 여러 장에 나눠 올립니다.** worker 하나가 `PLANNER_GPUS`장(기본 4, 24GB 기준)을 함께 쓰고 프롬프트를 하나씩 생성합니다. `GPUS`가 8장이면 worker 2개, 남는 GPU는 쉽니다. 1.7B 답변 단계는 기존처럼 GPU당 worker 1개에 batch를 씁니다. 모델이 GPU에 다 안 올라가면 CPU로 넘기지 않고 `FATAL`로 끝납니다. `Qwen3-8B`처럼 GPU 한 장에 들어가는 모델은 `PLANNER_GPUS=1`로 두면 GPU당 worker 1개에 batch를 씁니다. `.env`에서 바꿉니다.

```
PLANNER_MODEL=Qwen/Qwen3-32B   # 가중치 약 65GB (다운로드 디스크도 그만큼 필요)
PLANNER_GPUS=4
GPUS=4,5,6,7
```

**exp5의 실패를 반복하지 않기 위한 설계:** exp5는 답하는 호출 안에서 "먼저 정리하라"고 지시했고, 1.7B는 거의 항상 정리를 건너뛰었습니다. 여기서는 단계마다 별도 호출이고 앞 단계의 출력을 코드가 다음 프롬프트에 넣습니다. 그래서 건너뛸 수 없고, 비었는지는 `notes.csv`로 확인합니다. judge는 3단계의 답변만 봅니다.

```bash
git pull
bash run.sh build
bash run.sh test
bash run.sh models        # PLANNER_MODEL 다운로드 (setup은 받지 않음)
bash run.sh judge-check

LIMIT=5 bash run.sh exp6-slm   # 시험 실행: 32B 호출 35건, 답변 30건
bash run.sh logs exp6-slm      # "== finished"가 나오면 Ctrl+C
```

시험 실행 뒤에는 로그의 `empty or None`, `truncated` 비율과 plan·추출 내용을 확인합니다. plan이 요청에 대한 답이거나 지나치게 일반적이면 프롬프트를 고치고 `exp6_planner_<모델>/` 폴더를 옮긴 뒤 다시 시작합니다(5절의 설정 확인 때문). 결과 폴더는 docker를 통해서만 옮길 수 있습니다(11절).

```bash
grep -hE '"(planner|plan_big)_note"' ../../data/sungjin/results/run2/exp6_planner_Qwen3-1.7B/gen/*.jsonl | head -6
bash run.sh exp6-slm           # 본 실행. 시험 실행분은 이어서 씁니다
```

- **`RUN_NAME`은 exp3를 돌린 것과 같아야 합니다.** `hint`, `recall`, `extract`, `gold`를 `exp3_act_<모델>/`에서 읽습니다.
- **분량:** 32B 호출 7,000건(plan 1,000, 추출 6,000), 1.7B 답변 6,000건, 판정 API 6,000회. batch가 없어 32B 단계가 대부분을 차지합니다. 시간은 7,000 × 시험 실행의 `latency` ÷ worker 수로 가늠하세요.
- **결과:** `results/<RUN_NAME>/exp6_planner_<모델>/`의 `metrics.csv`, `differences.csv`, `notes.csv`.

| 비교 | 알 수 있는 것 |
|---|---|
| `plan_big` − `recall_big` | plan 단계의 효과 (둘 다 32B가 청크와 요청을 봄) |
| `recall_big` − `recall` | 추출 모델을 1.7B에서 32B로 바꾼 효과 |
| `plan_big` − `hint` | 전체 파이프라인의 효과 |
| `gold` − `plan_big` | 남은 차이 |

이 `plan`은 `FAILURE_ANALYSIS.md`의 `plan` 조건(같은 모델, 한 번의 호출)이 아니므로 P1 판정에는 쓰지 않습니다.

## 13. 진단(exp7)과 메모 SFT(exp8)

KnowAct Act에서 남은 실패가 어디서 오는지 가르고(exp7), 1.7B가 8B 없이 선호를 추출하도록 학습합니다(exp8).

### 13.1 처음부터 실행

이전 결과는 하나도 필요 없습니다. 새 `RUN_NAME`에서 exp3 → exp6 → exp7 → exp8을 차례로 만듭니다. 서버에 따로 올릴 파일도 없습니다(`git pull`이면 충분합니다).

```bash
git pull
LIMIT=5 RUN_NAME=trial bash run.sh exp7-all   # 시험 실행: 전체 흐름을 테스트 5개로
RUN_NAME=run3 bash run.sh exp7-all            # 본 실행 (.env의 RUN_NAME을 바꿔 두면 앞에 안 붙여도 됩니다)
bash run.sh status                            # 어느 단계인지와 그 단계의 진행률
bash run.sh stop exp7-all                     # 중단. 같은 명령으로 다시 시작하면 이어집니다
```

`exp7-all`은 다른 명령처럼 바로 돌아오고, 백그라운드에서 build, test, judge-check, setup 뒤에 아래 단계를 하나씩 실행합니다. 뒤 단계가 앞 단계의 결과를 읽으므로 **한 단계가 실패하면 거기서 멈춥니다.** 원인을 고치고 같은 명령을 다시 실행하면 끝난 작업은 건너뜁니다.

| 단계 | 내용 | 판정 API |
|---|---|---|
| `exp3-slm` | 9절. `hint`, `recall`, `extract`, `gold` (1.7B) | 12,000회 |
| `exp6-slm` | 12절. `recall_big`, `plan_big`. **`PLANNER_MODEL=Qwen3-8B`, `PLANNER_GPUS=1`로 고정**(보고한 exp6과 같은 설정, `.env`보다 우선) | 6,000회 |
| `exp7-notes` | 13.3절 | 9,240회 |
| `exp7-slm` | 13.3절 | 8,000회 |
| `exp8-slm` | 13.4절 | 18,000회 |

`.env`의 `GPUS`, `CPUS`를 씁니다. 하나씩 직접 실행해도 됩니다(`RUN_NAME=run3 bash run.sh exp3-slm`). exp3·exp6 결과가 없거나 `exp7-notes`가 끝나지 않았으면 생성 전에 `FATAL`로 멈춥니다.

**이미 끝난 결과에서 이어 하기:** 같은 `RUN_NAME`에 exp3과 exp6이 끝나 있으면 새로 만들 필요가 없습니다. build한 뒤 `exp7-notes` → `exp8-slm` 순으로 실행하세요. `exp7-slm`은 exp3과 exp6만 읽으므로 언제 실행해도 됩니다.

```bash
bash run.sh build && docker image prune -f        # 코드가 이미지에 들어가므로 고친 뒤에는 꼭 build
bash run.sh test
RUN_NAME=run1 bash run.sh exp7-notes              # 검증 240건 → 통과하면 본 판정 9,000건
bash run.sh logs exp7-notes                       # "judge vs labels" 두 줄 확인
LIMIT=5 RUN_NAME=run1 bash run.sh exp8-slm        # 시험 실행 (_trial 폴더). exp7-notes가 끝난 뒤에
RUN_NAME=run1 bash run.sh exp8-slm                # 본 실행
```

### 13.2 재현 범위

- 코드, 설정, seed, 검증 라벨(`note_labels.csv`, 메모 본문 포함)이 모두 저장소에 있어 같은 명령으로 전 과정을 다시 만들 수 있습니다. 설정과 git commit은 각 결과 폴더의 `config.json`에 남습니다.
- **수치가 완전히 같게 나오지는 않습니다.** SLM은 배치 단위로 seed를 정하므로 GPU 수, `SLM_BATCH`, OOM에 따른 배치 축소, 중단 후 이어하기가 다르면 샘플이 달라집니다. judge API도 temperature 0이지만 결정적이지 않습니다. 같은 `GPUS`로 끊김 없이 돌려야 가장 가깝습니다.
- 따라서 12절까지의 수치와 새 `run3`의 수치는 조금 다를 수 있습니다. 비교는 같은 `RUN_NAME` 안에서 하세요.

### 13.3 exp7: 진단

**`exp7-notes`** — gpt-5.1이 메모에 정답 선호가 적혔는지 판정합니다(`judge_notes.py`). 먼저 손으로 분류해 둔 메모 240건(`note_labels.csv`, 분류자 Claude)으로 판정기를 검증합니다. 일치율은 exp3 메모 160건과 exp6 메모 80건을 따로 로그에 남기고, **exp6 메모 80건의 일치율이 0.85 미만이면 멈춥니다.** 불일치는 `exp7_notes_<모델>/check.csv`에 있습니다. `NOTE_JUDGE` 프롬프트를 고친 뒤에는 build하고 다시 실행하면 됩니다. 통과하면 `recall`, `recall_big`, `plan_big` 메모 9,000건을 판정합니다.

판정기 수정 이력 (2027-01-02):

- 첫 검증은 160건에서 0.831로 멈췄습니다. 불일치 27건 중 22건이 라벨은 "적힘", 판정은 fail이었습니다. 이 22건의 Act 통과율은 82%로, 둘 다 "적힘"으로 본 35건(80%)과 비슷하고 둘 다 "안 적힘"으로 본 98건(30%)과 달라 판정기가 너무 엄격하다고 보았습니다.
- `NOTE_JUDGE`에서 시기, 빈도, 부위, 비교 대상 같은 세부는 빠져도 되고 핵심이 적혀 있으면 pass라고 명시했습니다.
- 라벨 5건을 "적힘"에서 "단서만"으로 바로잡았습니다(지도 수집 2, 금·은 액세서리 2, 디자이너 핸드백 1). 불일치 사례만 다시 읽었으므로 나머지 라벨의 오류는 확인하지 않았습니다.
- 프롬프트를 160건의 오류를 보고 고쳤으므로 그 일치율은 실제보다 높게 나올 수 있습니다. 그래서 160건에 없는 테스트에서 exp6 메모 80건을 새로 뽑아 분류하고, 통과 여부는 이 80건으로만 정합니다. 이 80건을 보고 프롬프트를 다시 고치면 새 표본이 필요합니다.
- 80건도 같은 분류자가 새 기준을 정한 뒤에 분류했으므로, 사람이 독립적으로 확인한 검증은 아닙니다.

**`exp7-slm`**

| 조건 | 입력 | 가르는 것 | 답변 수 |
|---|---|---|---|
| `gold_mixed` | exp6의 `recall_big` 메모 중간에 정답 선호 한 줄을 섞음 (간접 표현) | `gold`보다 낮으면 긴 메모에 묻힘 | 2,000 |
| `gold_only` | 정답 선호만, 이전 대화 없음 | `gold`보다 높으면 이전 대화가 방해 | 1,000 |
| `gold_big` | `gold`와 같은 입력, `NOTE_MODEL`(8B)이 답변 (간접 표현) | 오르면 1.7B의 적용 한계, 같으면 채점·데이터를 의심 | 2,000 |
| `plan_forced` | `hint`, thinking의 앞부분을 "이전 대화에서 말한 것부터 적는다"로 미리 채움 | P1 (planning) | 3,000 |

`plan_forced`는 조건이 성립했는지 먼저 확인해야 합니다. `history_use.csv`의 `uses_history`(thinking에 이전 대화에만 있는 단어가 2개 이상)가 `hint`보다 뚜렷하게 높지 않으면 P1 판정에 쓰지 않습니다. `placebo`는 다른 페르소나의 대화로 센 값입니다.

### 13.4 exp8: 메모 SFT

입력은 exp3 `recall`과 같고 메모를 쓰는 방식만 다릅니다. 답변은 모두 학습하지 않은 1.7B가 `hint` 지시와 메모로 씁니다.

| 조건 | 메모를 쓰는 모델 |
|---|---|
| `recall_fs` | 학습 없음. 학습 묶음의 예시 3개(표현 유형별 1개)를 프롬프트에 넣음 |
| `sft_gold` | 정답 선호 한 줄을 thinking 없이 내도록 LoRA 학습 |
| `sft_teacher` | exp6의 8B thinking + 메모를 따라 하도록 LoRA 학습. `exp7-notes`에서 선호가 적혔다고 판정된 것만 |

- **5-fold:** 페르소나 50명을 10명씩 나눕니다. 각 어댑터는 36명으로 학습하고 4명은 dev loss 확인, 10명은 평가에 씁니다. 평가 페르소나의 선호 문장은 학습에서 뺍니다. 1,000개 테스트 모두 학습에 쓰지 않은 어댑터가 메모를 씁니다.
- **학습 설정:** LoRA r=16, alpha 32, lr 1e-4, 3 epoch, batch 8. OOM이면 `SFT_MICRO_BATCH`(기본 4)를 반으로 줄이며, 결과는 달라지지 않습니다.
- **복구:** 끝난 어댑터만 저장하므로 중간에 죽으면 그 어댑터만 처음부터 다시 학습합니다.
- **`LIMIT`:** 시험용입니다. 평가할 `LIMIT`개 테스트에서 뽑은 예시 `LIMIT`개로 학습하므로 수치에는 의미가 없습니다. 결과는 `_trial` 폴더에 따로 둡니다.
- **시간:** 로그의 `sec_per_step` × 약 6,500 step ÷ GPU 수로 가늠합니다(어댑터 10개).

| 비교 (`differences.csv`) | 알 수 있는 것 |
|---|---|
| `sft_*` − `recall_fs` | 형식이 아니라 추론을 배웠는가 |
| `sft_*` − `recall_big`, `plan_big` | 1.7B 단독이 8B 메모를 따라잡았는가 |
| `sft_teacher` − `sft_gold` | 추론 과정을 가르칠 필요가 있는가 (학습 예시 수도 다름) |
| `gold` − `sft_*` | 남은 여지 |

학습에 정답 대화만 쓰므로 "관련 선호가 없으면 None"은 배우지 않습니다. 검색 결과를 넣는 실험에 이 어댑터를 그대로 쓰지 마세요.

## 14. API 호출량

`exp8-slm`은 판정에 18,000회(메모 9,000 + 답변 9,000), `exp7-slm`은 8,000회, `exp7-notes`는 9,240회를 씁니다.

`exp6-slm`은 판정에 6,000회를 씁니다.

`exp5-slm`은 판정에 3,000회를 씁니다.

`exp4-slm`은 판정에 6,000회를 씁니다.

`exp3-slm`은 판정에 12,000회를 씁니다(`exp2-slm`의 Act 기준 1회 평균 입력 약 1,040토큰, 출력 약 55토큰).

`exp2-slm`은 생성은 로컬 GPU에서 하고, 판정에만 OpenAI API(gpt-5.1, flex)를 6,000회 씁니다. 재시도분은 별도이며 실제 토큰 수는 `judge.jsonl`에 기록됩니다.

gpt-6-luna를 백본으로 하는 평가는 현재 실행 대상에서 제외했습니다.
