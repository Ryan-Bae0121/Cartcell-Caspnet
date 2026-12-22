# GPU 머신 Handoff — cartcell MHC-II predictor

작성: **2026-12-22** · 대상: GPU가 있는 다른 컴퓨터에서 학습을 이어받을 사람(또는 나 자신)

> **이 문서 하나만 읽고 GPU 머신에서 학습을 시작할 수 있게** 쓴 문서입니다.
> 배경·가설·측정 결과의 전체 기록은 [`project_status.md`](project_status.md)가 기준 문서이고,
> 이 문서는 거기서 **"GPU에서 돌려야 하는 일"만 뽑아낸 실행 지시서**입니다.
>
> 숫자의 근거나 "왜 이렇게 됐는지"가 궁금하면 `project_status.md`의 해당 §를 보세요.
> 아래에서 §5.8 같은 표기는 전부 그 문서의 절 번호입니다.

---

## 0. 왜 GPU로 옮기는가

지금까지 전부 **CPU 전용 PyTorch**(Intel Core Ultra 7 155H, 22 logical core)에서 돌렸습니다.

### CPU 실측 (2026-12-22, 경합 없는 상태에서 직접 측정)

batch 32, train-fold 20,502행 → **641 batch/epoch**:

| | params | fwd+bwd+step | batch 조립 | epoch | 5-fold × 400 ep |
|---|---|---|---|---|---|
| Phase2 | 235,492 | 38.5 ms/batch | 2.3 ms | **26.2 s** | **14.5 h** |
| Phase3 | 269,235 | 48.6 ms/batch | 2.3 ms | **32.6 s** | **18.1 h** |
| no-routing | 269,235 | 40.7 ms/batch | 2.3 ms | **27.6 s** | **15.3 h** |
| | | | | | **합계 48 h** |

`project_status.md`가 적은 86 h는 median 41 s/epoch 기준인데, 그건 **다른 학습과
경합하던 상태**의 값입니다. 단독 실행이면 CPU로도 48 h입니다. 둘 다 맞는 숫자고,
병렬로 여러 run을 돌리면 86 h 쪽에 가까워집니다.

### RTX 4090 추정: **세 모델 합쳐 6–12 h** (순차), fold 병렬이면 **2–4 h**

> ⚠️ **추정입니다. §4.1 스모크 테스트에서 실측하고 일정을 확정하세요.**

근거와 한계:

- **모델이 아주 작습니다** — 235k / 269k 파라미터. batch 32에서 4090의 연산 능력은
  전혀 한계가 아닙니다. 병목은 **커널 런치 오버헤드와 Python 루프**입니다.
- 그래서 기대 가속은 **4–8배**지, 20배가 아닙니다. 한 step이 GPU에서 3 ms면 Phase2는
  epoch 3.4 s(5-fold×400 = 1.9 h), 8 ms면 epoch 6.6 s(3.7 h) — 이 구간이 추정 범위입니다.
- **batch 조립 2.3 ms/batch는 GPU가 줄여주지 못합니다**(host 측 pandas `.iat` + `torch.stack`).
  CPU에서는 전체의 5% 남짓이지만 **GPU에서는 30–40%까지 올라갑니다.** 즉 GPU에서는
  이게 두 번째 병목이 됩니다.
- **fold 병렬이 가장 효과적입니다.** 5 fold는 서로 독립이고 resume 로직도 fold 단위라
  `ONLY_FOLDS`로 쪼개 동시 실행해도 안전합니다. 모델 하나가 24 GB 중 1 GB도 안 쓰므로
  4090 한 장에 4–6개 프로세스를 올릴 수 있고, 각각이 런치 오버헤드 바운드라
  **동시 실행이 거의 선형으로 이득**입니다.

권장 실행 순서 (의존성 때문에 2단계):

```
1단계: Phase2 fold 0..4 를 동시에 5개      -> 약 0.5-1 h
2단계: Phase3 fold 0..4 + no-routing fold 0..4 를 동시에 (총 10개, 4-6개씩 나눠서)
                                            -> 약 1.5-3 h
```

Phase3·no-routing은 Phase2 체크포인트를 warm-start하므로 **1단계가 전부 끝난 뒤**
2단계를 시작해야 합니다.

---

## 1. 지금까지 뭘 했나 (요약 타임라인)

원래 서버(`eantec-server`)가 유실돼 커스텀 코드가 날아갔고, `s7776d/CapsNet-MHC`를
베이스로 **로컬에서 재구성**한 게 이 저장소입니다.

| 시기 | 한 일 | 결과 |
|---|---|---|
| 9월 | 데이터 파이프라인 + Phase2(CNN+CoreRegister) + Phase3(CapsNet+routing) + Ensemble 재구성 | 동작 |
| 10월 초 | LOMO(leave-one-molecule-out) 착수 | 49 allele × 2모델, CPU 50h — Colab GPU로 이전 시도 |
| 10월 말 | **pseudo-sequence를 실서열로 교체** (placeholder sha256 → IMGT 유래 34-mer) | 68/68 `source=real`. placeholder 시절 결과는 전부 `deprecated_placeholder_era/`로 격리 |
| 11월 초 | **register-shift 실험** (민감도 대조군 5종 포함) | **가설 3조항 전부 기각** (§4) |
| 11월 초 | routing ablation (`routing_iters: 1`) + coupling 진단 2종 | **routing 기여 0** (+0.002, p=0.373), 메커니즘까지 측정 (§6) |
| 11/11 | 수렴 프로브 1 fold × 150 epoch | **50 epoch 예산이 Phase2를 훨씬 더 굶겼음** → 회귀 격차 +0.132 → +0.037 (§5.6) |
| 11/11 | Phase2만 400 epoch | **epoch ~301에서 평평.** 공정 예산은 50이 아니라 300+ (§5.7) |
| 11/19 | 세 모델 모두 400 epoch (1 fold) | **회귀 우위 소멸, 부호 역전** (−0.032) (§5.8) |
| 11/23 | NetMHCIIpan-4.3 비교 입력 생성 | 13,184쌍/45 allele/4회 제출분 작성 — **제출 못 함(라이선스·서버 접근 불가)** |
| 11/24~ | — | 중단 |

### 검증된 핵심 결론 (예산과 무관 = 재학습해도 안 바뀜)

1. **CapsNet은 binding core를 식별해서 잘하는 게 아니다.** `same_core_rate` Phase2 0.412 / Phase3 0.403, **랜덤 null이 0.416** — 세 모델 다 null과 구분 안 됨 (§4.1)
2. **CNN보다 정확하지도 않다** (0.412 vs 0.403) (§4.2)
3. **dynamic routing 기여는 0.** routing 제거해도 차이 없음(p=0.373). coupling 변동의 **88–91%가 입력 무관 고정 패턴**, 입력 의존 성분은 9–12%뿐. 반복을 10회로 늘려도 그 비율은 평평. 예산을 8배 늘려 `|W|`가 init의 **9–15배**까지 자란 뒤에도 여전히 0 (§6)
4. **Phase3는 민감도 대조군을 통과 못 한다** — `scramble_all/shift_flank` 비가 Phase2 1.48 vs Phase3 **0.81**. 조성·길이 같은 거친 특징에 의존한다는 증거 (§4.4)

### 지금까지 돌린 학습 **전부** (디렉터리별 실측)

"재학습 이미 돌리지 않았나?"라는 질문이 반복돼서, `fold_report_*.json`의 `best_epoch`과
`trace/*.jsonl` 줄 수(= 실제 돌아간 epoch 수)를 전수 조사한 결과입니다.

| 디렉터리 | 날짜 | fold | 예산 | best_epoch | 성격 |
|---|---|---|---|---|---|
| `reports_phase2_realpseudo/` | 10/25 | 2 | 50 | 0, 2 | 실서열 전환 직후 스모크 |
| `reports_phase2_final/` | 10/25 | **5** | 50 | 29,27,16,28,13 | round 1 (λ_reg 불일치) |
| `reports_phase3_final/` | 10/31~11/1 | **5** | 50 | 38,2,23,37,18 | round 1 |
| `reports_phase3_norouting/` | 11/1 | **5** | 50 | 37,2,17,11,30 | round 1 ablation |
| `reports_phase2_m2/` | 11/2~3 | **5** | 50 | 42,37,47,35,44 | **round 2 (§5.2 출처)** |
| `reports_phase3_m2/` | 11/3~4 | **5** | 50 | 48,41,38,34,47 | **round 2** |
| `reports_phase3_norouting_m2/` | 11/4 | **5** | 50 | 49,49,39,34,47 | **round 2** |
| `reports_probe_phase2/` | 11/9~11 | 1 | 150 | 146 | 수렴 프로브 (§5.6) |
| `reports_probe_phase3/` | 11/10 | 1 | 150 | 125 | 수렴 프로브 |
| `reports_probe_norouting/` | 11/11 | 1 | 150 | 124 | 수렴 프로브 |
| `reports_probe_phase2_long/` | 11/11 | 1 | **400** | 370 | 400 프로브 (§5.7) |
| `reports_probe_phase3_long/` | 11/11 | 1 | **374에서 중단** | — | fold_report 없음, trace만 374줄 |
| `reports_probe_norouting_long/` | 11/19 | 1 | **400** | 392 | 400 프로브 (§5.8) |
| `reports_ensemble_real/` | 11/24 | — | — | — | m2 기반 alpha sweep |
| `reports_lomo_timing/` | 11/25 | — | 30/40 | — | LOMO 1 allele 소요시간 측정 |

**결론: 재학습은 세 번 돌렸지만, 400 epoch × 5-fold는 한 번도 안 돌렸습니다.**

- 5-fold 완주한 건 **round 1(10/25~11/1)과 round 2(11/2~11/4)** 두 라운드 = 6개 run.
  전부 **50 epoch 예산**입니다 (`best_epoch`이 전부 ≤49로 예산에 붙어 있음).
- 400 epoch을 받은 건 **`reports_probe_*_long/` 세 개뿐이고 전부 fold 0 하나**입니다.
  `trace/*.jsonl` 줄 수로 확인: phase2_long **400줄**, norouting_long **400줄**,
  phase3_long **374줄**(중단, `fold_report_0.json` 자체가 없음).
- 즉 **§5.8의 부호 역전(−0.032)은 fold 0 한 개의 궤적**이고, 작업 A는 이걸
  5-fold + test 부트스트랩 CI로 확정하는 일입니다. **처음 돌리는 게 맞습니다.**

> `reports_probe_phase3_long/`에 `fold_report_0.json`이 없다는 건 **그 run이 정상
> 종료하지 못했다**는 뜻입니다. trace는 374 epoch까지 남아 있어 §5.8의 분석은 가능했지만,
> 작업 A에서 Phase3가 같은 지점에서 또 죽을 수 있으니 **로그를 보고 원인을 먼저
> 확인**하세요(OOM / 절전 / 수동 중단 구분).

### 마지막으로 돌린 것 (11/25) — LOMO 1 allele 소요시간 측정

`reports_lomo_timing/`: `DQA1*05:01-DQB1*04:02` 한 개(test 660행, positive 17개),
Phase2 30 epoch + Phase3 40 epoch. 결과는 `lomo_per_allele.csv`에 있습니다
(Phase2 AUROC 0.792 / r 0.477, Phase3 AUROC 0.815 / r 0.567).

같은 디렉터리의 `timing.log`는 **11/24의 실패 기록**입니다 —
`17 alleles have no pseudo-sequence: ['DPB1*01:01', ...]`로 죽었습니다.
그 뒤 `lomo_pool.txt`를 재생성해서 해결됐고, **지금은 68/68 전부 커버됩니다**
(실측: pool 32,035행 / 68 allele, 누락 0). **이 로그를 보고 LOMO가 깨져 있다고
오해하지 마세요** — 고쳐진 뒤의 로그가 아닐 뿐입니다.

### 지금 **무효**인 숫자 (재학습으로 다시 써야 함)

- `project_status.md` **§5.2 / §5.3의 모든 성능표와 부트스트랩 CI**
- README의 5-fold CV 결과표
- §7의 논문 서술 중 괄호 안 회귀 수치

이유: 전부 **50 epoch 예산**에서 나왔는데, 그 예산이 Phase2에 **6배 부족**했습니다.
그래서 "Phase3가 회귀에서 +0.128 앞선다"가 예산을 맞추면 **−0.032(부호 역전)**가 됩니다.

---

## 2. GPU에서 돌려야 하는 일

### 작업 A (1순위) — 세 모델 × 5-fold × 400 epoch 재학습

**이게 끝나야 다른 모든 게 가능합니다.** §5.8의 부호 역전은 아직 **fold 0 validation 궤적 하나**이고,
5-fold + test-set 부트스트랩 CI 없이는 논문에 못 씁니다.

| 모델 | config | 출력 디렉터리 |
|---|---|---|
| Phase2 (CNN) | `config/phase2.json` | `reports_phase2_m3/` |
| Phase3 (routing 3) | `config/phase3.json` | `reports_phase3_m3/` |
| no-routing (routing 1) | `config/phase3_norouting.json` | `reports_phase3_norouting_m3/` |

`m3`는 "400 epoch 라운드"라는 뜻입니다. **`m2`를 덮어쓰면 안 됩니다** — 50 epoch 결과는
정정 기록으로 남겨야 하고, 게다가 resume 로직이 m2의 완료된 fold를 "이미 끝남"으로
보고 건너뛰어 **조용히 50 epoch 가중치를 섞습니다.**

### 작업 B (A와 병행 가능) — DeepMHCII 외부 비교 + ablation

회의록 과제: "deep mhc II랑 우리거 비교 TEST & ablation".
→ **DeepMHCII** (You et al., Bioinformatics 2022) · https://github.com/yourh/DeepMHCII

NetMHCIIpan-4.3 대신 이걸 쓰는 이유: NetMHCIIpan은 라이선스/서버 접근에서 막혔고(입력
파일은 `netmhc2pan_compare/`에 다 만들어 뒀으나 제출 불가), DeepMHCII는 코드 공개 +
로컬 실행 가능 + **binding core 예측이 내장**이라 우리 register 연구와 직접 맞붙습니다.
사전학습 가중치 공개 여부는 미확인 — README 흐름상 **직접 학습해야 할 가능성이 큽니다**.

공정 비교 조건:
- **우리 train/test split과 동일한 5-fold 인덱스**로 DeepMHCII를 학습할 것. 저쪽 논문의
  BD2016 벤치마크 숫자를 인용하면 데이터가 달라 비교 불가입니다.
- **DeepMHCII도 수렴 프로브부터.** 우리만 400 주고 저쪽은 기본값으로 두면, 우리가
  11월에 당한 예산 artifact를 반대 방향으로 재현하게 됩니다.
- core 예측은 `core_baseline.py` / `register_shift.py`와 **같은 기준**으로 비교.
  그 기준은 `1/n` 근사가 아니라 **열거(enumeration)로 구한 두 개의 chance level**입니다 —
  **A** 모델의 실제 출력 공간(T=17 tensor 위치) 균일, **B** 유효 anchor window(L−9+1)만
  균일(= peptide 위치를 이미 안다고 쳐주고 register만 묻는 기준). 9-mer가 한 peptide 안에서
  반복될 수 있고 `same_core`가 인덱스가 아니라 **9-mer 문자열**로 정의되므로 열거가 필요합니다.
  DeepMHCII의 core 출력도 **같은 두 기준에 대고** 재야 합니다.

ablation 축은 이미 코드에 다 있습니다:

| 축 | 거는 법 |
|---|---|
| dynamic routing | `config/phase3_norouting.json` (`routing_iters: 1`) — 작업 A에 포함 |
| core conditioning | `core_conditioning: false` (phase2/phase3 양쪽 플래그 있음) |
| MHC branch | `ablate_pseudo.py` — zero / permute / swap / unseen 4종, 재학습 불필요 |
| 외부 비교 | DeepMHCII interaction layer |

> **미리 정해둘 것:** 우리 `CoreRegister`는 `mhc_vec`을 **core 선택 이후에** 융합하므로
> `pos_prob`가 구조적으로 allele에 의존할 수 없습니다(`ablate_pseudo.py` 주석에 기록).
> DeepMHCII는 반대로 allele-peptide interaction을 core 선택 단계에서 씁니다.
> 즉 이 비교의 진짜 질문은 "누가 AUROC 높나"가 아니라
> **"core 선택을 allele에 조건화하는 게 실제로 이득인가"** 입니다.

---

## 3. GPU 머신 세팅

### 3.1 코드 가져오기

```bash
git clone https://github.com/Ryan-Bae0121/Cartcell-Caspnet.git
cd Cartcell-Caspnet
```

> ⚠️ **옮기기 전에 로컬에서 먼저 commit/push 하세요.** 현재 작업 트리에 미커밋 변경이
> 약 54건 있습니다(`netmhc2pan_*.py`, `reports_ensemble_real/`, `deprecated_placeholder_era/`,
> `lomo.py`/`ensemble.py` 수정 등). 푸시 안 하면 GPU 머신이 낡은 코드를 받습니다.

이 저장소는 **베이스 프레임워크를 포함하지 않습니다.** 원래 설계는
`codes/custom_codes/`를 `s7776d/CapsNet-MHC` 클론 안에 끼워 넣는 것이지만,
**작업 A·B는 베이스 프레임워크 없이 `codes/custom_codes/` 단독으로 돌아갑니다**
(상대 경로가 `../../custom_dataset/`만 참조). 베이스 클론은 불필요합니다.

### 3.2 데이터 — 이미 저장소에 들어 있음

```
custom_dataset/Anthem_dataset/
  raw/merged_data_without.csv   원본 34,411 쌍
  train_data.txt                25,628 행   (tracked)
  test_data.txt                  6,407 행   (tracked)
  mhc_ii_pseudo.csv             68 allele × 34-mer, 전부 source=real  (tracked)
  lomo_pool.txt                 gitignore — 필요하면 run_pipeline.sh로 재생성
```

**`run_pipeline.sh`를 다시 돌리지 마세요.** train/test split이 바뀌면 11월 프로브
결과(§5.6–5.8)와 비교가 깨집니다. 저장소에 들어 있는 `train_data.txt` / `test_data.txt`를
그대로 쓰는 게 맞습니다.

무결성 확인:

```bash
wc -l custom_dataset/Anthem_dataset/train_data.txt   # 25629 (헤더 포함)
wc -l custom_dataset/Anthem_dataset/test_data.txt    #  6408
grep -c "real" custom_dataset/Anthem_dataset/mhc_ii_pseudo.csv   # 68
```

### 3.3 체크포인트는 안 옮겨도 됩니다

`.gitignore`가 `**/checkpoints/`와 `*.pt`를 제외합니다(run당 24MB). 작업 A는
Phase2부터 새로 학습하고 Phase3가 그 결과로 warm-start하므로 **체인 전체가 GPU
머신에서 자급자족**합니다. 옮길 게 없습니다.

### 3.4 의존성

`requirements.txt`가 없습니다(미작성). 필요한 건 이게 전부입니다:

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cu121   # CUDA 버전에 맞게
pip install numpy pandas scikit-learn scipy
```

코드가 쓰는 건 `torch`, `numpy`, `pandas`, `sklearn`(metrics), `scipy`(stats)뿐입니다.
로컬은 PyTorch 2.7.1+cpu였고, GPU 머신은 CUDA 빌드면 버전 자유입니다.

### 3.5 GPU 인식 확인

`train_phase2.py` / `train_phase3.py` / `lomo.py`에 **CUDA 자동 감지 + CPU fallback**이
이미 들어 있습니다:

```python
DEVICE = torch.device(os.environ.get("DEVICE") or ("cuda" if torch.cuda.is_available() else "cpu"))
```

학습 시작 로그에 `device cuda`가 찍히는지 **반드시 확인**하세요. `cpu`로 찍히면
그냥 느려질 뿐 조용히 완주합니다(= 86시간 날림). 강제 지정은 `DEVICE=cuda`.

---

## 4. 실행 커맨드 (작업 A)

```bash
cd codes/custom_codes
mkdir -p logs          # .gitignore 대상이라 fresh clone에는 없습니다 (tee가 실패함)
```

### 4.1 먼저 스모크 테스트 (10분)

```bash
EPOCHS=2 N_FOLDS=2 OUT_DIR=reports_smoke_phase2 python train_phase2.py
```

`device cuda`가 찍히는지, epoch당 몇 초인지 확인합니다. **여기서 측정한 epoch 시간 ×
400 × 5 fold × 3 모델**이 실제 소요 시간입니다. 끝나면 `reports_smoke_*`는 지우세요.

### 4.2 본 학습 — 순서가 중요합니다

Phase3는 Phase2 체크포인트에서 warm-start하므로 **반드시 Phase2 먼저**, 그리고
**`PHASE2_CKPT_DIR`를 m3로 넘겨야 합니다.**

```bash
# 1) Phase2 (CNN) — 약 17h CPU 기준
EPOCHS=400 TRACE=1 OUT_DIR=reports_phase2_m3 \
  python train_phase2.py 2>&1 | tee logs/m3_phase2.log
```

```bash
# 2) Phase3 (routing 3) — Phase2 m3 체크포인트로 warm-start
EPOCHS=400 TRACE=1 OUT_DIR=reports_phase3_m3 \
  PHASE2_CKPT_DIR=reports_phase2_m3/checkpoints \
  python train_phase3.py 2>&1 | tee logs/m3_phase3.log
```

```bash
# 3) no-routing (routing 1) — 같은 Phase2 m3 체크포인트
EPOCHS=400 TRACE=1 OUT_DIR=reports_phase3_norouting_m3 \
  PHASE3_CONFIG=config/phase3_norouting.json \
  PHASE2_CKPT_DIR=reports_phase2_m3/checkpoints \
  python train_phase3.py 2>&1 | tee logs/m3_norouting.log
```

> 🚨 **`PHASE2_CKPT_DIR`를 빼먹으면 재앙입니다.** config의 기본값이
> `reports_phase2_m2/checkpoints`(50 epoch 가중치)라, GPU 머신에 m2가 있으면
> **400 epoch Phase3가 50 epoch Phase2에서 warm-start**합니다 — 에러 없이, 조용히.
> m2가 없으면 그냥 실패하므로 오히려 안전합니다.
>
> 그리고 **Phase2가 실패하면 Phase3를 돌리지 마세요.** 같은 이유로 오염됩니다.

### 4.2b fold 병렬 (4090 권장)

§0의 2단계 실행을 그대로 옮기면 이렇습니다. 같은 `OUT_DIR`을 공유해도 fold별로
파일을 따로 쓰므로 충돌하지 않습니다.

```bash
# 1단계: Phase2 5 fold 동시
for f in 0 1 2 3 4; do
  EPOCHS=400 TRACE=1 ONLY_FOLDS=$f OUT_DIR=reports_phase2_m3 \
    python train_phase2.py > logs/m3_phase2_f$f.log 2>&1 &
done
wait
```

```bash
# 2단계: Phase3 + no-routing, 1단계가 끝난 뒤에
for f in 0 1 2 3 4; do
  EPOCHS=400 TRACE=1 ONLY_FOLDS=$f OUT_DIR=reports_phase3_m3 \
    PHASE2_CKPT_DIR=reports_phase2_m3/checkpoints \
    python train_phase3.py > logs/m3_phase3_f$f.log 2>&1 &
done
wait
for f in 0 1 2 3 4; do
  EPOCHS=400 TRACE=1 ONLY_FOLDS=$f OUT_DIR=reports_phase3_norouting_m3 \
    PHASE3_CONFIG=config/phase3_norouting.json \
    PHASE2_CKPT_DIR=reports_phase2_m3/checkpoints \
    python train_phase3.py > logs/m3_norouting_f$f.log 2>&1 &
done
wait
```

> **주의 1:** 동시 실행 개수는 `nvidia-smi`로 GPU 사용률을 보며 정하세요. 사용률이
> 100%에 붙으면 더 늘려도 이득이 없고, 50% 아래면 더 올릴 수 있습니다.
> **주의 2:** OOF/test 예측을 합치는 마지막 단계가 **fold가 전부 있어야** 돌아갑니다.
> `ONLY_FOLDS`로 쪼개면 스크립트가 "per-fold 결과만 썼다"고 알리고 종료하므로,
> 전부 끝난 뒤 **`ONLY_FOLDS` 없이 같은 커맨드를 한 번 더** 실행하세요 —
> resume이 학습은 건너뛰고 집계만 수행합니다.

### 4.3 환경변수 정리

| 변수 | 역할 |
|---|---|
| `EPOCHS` / `N_FOLDS` / `BATCH_SIZE` | config 값 덮어쓰기 |
| `OUT_DIR` | 출력 디렉터리 (config의 `out_dir` 덮어씀) |
| `PHASE2_CONFIG` / `PHASE3_CONFIG` | config 파일 교체 |
| `PHASE2_CKPT_DIR` | Phase3 warm-start 소스 |
| `WARM_START` / `WARM_START_CORE_ONLY` | warm-start 동작 |
| `ONLY_FOLDS` | 특정 fold만 (예: `ONLY_FOLDS=0`) |
| `TRACE=1` | 매 epoch 지표를 `<out_dir>/trace/*.jsonl`에 기록 — **켜 두세요**, 수렴 판정에 필요 |
| `DEVICE` | `cuda` / `cpu` 강제 |

### 4.4 중단되면

세 스크립트 전부 **fold 단위 resume**입니다. fold 결과를 즉시 디스크에 쓰고, 다음
실행에서 이미 있는 fold는 건너뜁니다. **같은 커맨드를 그대로 다시 치면 됩니다.**

---

## 5. GPU로 옮길 때의 함정

### 5.1 `batch_size`를 바꾸지 마세요 ⚠️

GPU에서 batch 32는 작아 보이고 올리고 싶어집니다. **올리면 §5.6–5.8 프로브와 비교가
깨집니다.** 그 프로브들이 "공정 예산은 400"을 정해준 근거인데, batch를 바꾸면 유효
학습률·step 수·수렴 지점이 전부 달라져서 400이라는 숫자 자체가 무효가 됩니다.
속도를 위해 batch를 올리려면 **수렴 프로브부터 다시** 돌려야 합니다 —
그게 더 비쌉니다.

### 5.2 GPU 가속폭이 기대보다 작습니다 — 그래서 fold 병렬이 답입니다

§0의 실측대로 파라미터가 235k–269k, batch 32입니다. 4090의 연산 능력은 한계가 아니고
**커널 런치 오버헤드와 Python 루프가 병목**이라 단일 run 가속은 4–8배에 그칩니다.
`nvidia-smi`에서 사용률이 낮게 뜨는 게 정상이고, 고장이 아닙니다.

그래서 **batch를 키우는 게 아니라 프로세스를 늘리는 게 정답**입니다(§4.2b).
batch를 키우면 §5.1대로 실험 자체가 무효가 되지만, fold 병렬은 **각 fold가 원래
독립이라 숫자가 전혀 바뀌지 않습니다.**

batch 조립(2.3 ms/batch, host 측)은 GPU가 못 줄입니다 — CPU에서 전체의 5%였던 게
GPU에서는 30–40%가 됩니다. 더 짜내고 싶으면 `data_provider.iter_batches`가
매 배치마다 하는 pandas `.iat` 조회 + `torch.stack`을 **epoch 시작 전에 한 번
통째로 스택해 두고 슬라이스**하도록 바꾸면 됩니다. batch 구성과 순서가 그대로라
**결과에 영향이 없는 안전한 최적화**입니다. 다만 §4.1에서 실측해 보고 실제로
병목일 때만 손대세요.

### 5.3 CPU 프로브 ↔ GPU 본 학습 숫자는 정확히 일치하지 않습니다

§5.6–5.8의 1-fold 프로브는 CPU에서 나왔습니다. GPU는 연산 순서·비결정성 때문에
같은 시드(42)로도 소수점 아래가 달라집니다. **방향과 크기가 재현되면 성공**이고,
정확한 일치를 기대하면 안 됩니다. 이걸 미리 적어두는 이유는, 재학습 결과가 −0.032와
조금 다를 때 "GPU 때문인가?"로 또 며칠 쓰지 않기 위해서입니다.

### 5.4 체크포인트 선택 기준은 건드리지 마세요

`selection_score()`의 **`mean(AUROC, Pearson r)` 복합 기준**은 그냥 고른 게 아닙니다.
val_loss로 고르면 epoch 0을 고르고(알려진 버그), AUPRC도 흔들렸고, AUROC 단독은
fold 2·3에서 epoch 0을 골랐습니다. 세 모델이 **같은 기준**을 쓰는 게 비교의 전제입니다
(§5.1).

### 5.5 Windows였다면 — Modern Standby

GPU 머신이 Windows면 이것부터 확인하세요. 프로세스가 죽지 않고 **그냥 느려집니다**
(실제 피해: 11시간 20분에 2 epoch → 완주 예상 176일). Kernel-Power event 506/507로 확인.

```powershell
powercfg /change standby-timeout-ac 0; powercfg /change hibernate-timeout-ac 0; powercfg /change monitor-timeout-ac 0
```

Linux면 해당 없음.

---

## 6. 끝나면 뭘 가져와야 하나

GPU 머신에서 이 파일들을 커밋해서 푸시하면 분석은 로컬에서 할 수 있습니다
(체크포인트와 per-row 예측 덤프는 `.gitignore` 대상 — 안 가져와도 됩니다).

```
reports_phase2_m3/            fold_report_*.json, *_summary.json, test_metrics.json, trace/*.jsonl
reports_phase3_m3/            동일
reports_phase3_norouting_m3/  동일
logs/m3_*.log
```

단, **부트스트랩 CI(§5.3 형식)를 다시 뽑으려면 per-row 예측이 필요합니다.**
`oof_predictions.tsv` / `test_predictions.tsv`는 gitignore 대상이니,
CI 재산출을 GPU 머신에서 할 게 아니라면 그 파일들은 별도로(압축해서) 옮기세요.

재학습 뒤 로컬에서 다시 써야 할 것:

- [ ] `project_status.md` §5.2 / §5.3 표 전면 교체 + 부트스트랩 CI 재산출
- [ ] §7 논문 서술의 괄호 안 회귀 수치
- [ ] README 5-fold CV 결과표
- [ ] **분류 트레이드오프 재확인** — 프로브에서 AUROC 격차가 오히려 벌어졌고(0.855 vs 0.807)
      복합 지표로는 Phase2가 역전했습니다. 사실이면 "회귀는 CapsNet, 분류는 CNN"이
      **"CapsNet의 이득은 회귀에 한정되고 그마저 작다"**로 약해집니다 — 서술 전체가 달라집니다.

---

## 7. 재학습 이후로 미뤄둔 실험 (지금 하면 다시 해야 함)

- **국소 셔플 대조군** — `scramble_all`이 이미 조성을 보존하므로 조성 보존 대조군은
  새로 얻는 게 없습니다. 필요한 건 **3-mer/4-mer 블록 단위 셔플**: 국소 순서는 보존하고
  전역 배치만 깨서 Phase3가 쓰는 특징의 **입자 크기**를 재는 설계입니다.
  전역에 둔감 + 국소에 민감 → "짧은 motif", 둘 다 둔감 → "정말 조성만".
- **per-allele register 측정** — pseudo-sequence가 실서열이 됐으므로 이제 가능
- **register-shift 그림에 core-tracking 패널 추가**
- **LOMO 전체 재실행** — 68 allele × 2모델. placeholder 시절에 "MHC branch가 held-out
  allele에서 inert"라는 결과가 나왔는데, 그건 placeholder라서 당연한 거였습니다.
  실서열로 다시 봐야 의미가 있고, 이건 **GPU에서 돌릴 가치가 가장 큰 후속 작업**입니다
  (CPU 약 51 h — §0 실측 기준 allele당 약 45분 × 68; **4090이면 6–13 h**, allele 병렬이면
  더 짧습니다). 11/25에 1 allele로 소요시간만 재 뒀고(§1), pool은 현재 정상입니다.
  **단, `config/lomo.json`의 예산도 `phase2_epochs: 30` / `phase3_epochs: 40`으로
  구 예산입니다** — 작업 A에서 공정 예산이 확정되면 LOMO 예산도 같이 올려야 하고,
  안 그러면 §5.6과 똑같은 artifact를 LOMO에서 반복하게 됩니다.

## 8. 사람이 해야 하는 일 (코드로 안 되는 것)

- [ ] **NetMHCIIpan-4.3 라이선스** — DTU 서버가 이 환경에서 접근 불가(HTTP 000).
      제출 입력은 `netmhc2pan_compare/`에 완성돼 있음(13,184쌍 / 45 allele / 4회 제출분,
      peptide 모드 필수). 라이선스가 풀리면 제출 → `netmhc2pan_parse.py`로 파싱.
- [ ] **DeepMHCII 사전학습 가중치 공개 여부 확인** — 없으면 우리 split으로 직접 학습
- [ ] **선행 연구가 core 식별을 어떻게 평가하는지 문헌 조사** — 우리 `same_core_rate` +
      열거 기반 chance level(A/B) 기준이 통용되는 방식인지, 아니면 우리가 새로 세운
      기준인지. 후자면 그 자체가 contribution으로 쓸 수 있습니다.

---

## 부록 — 파일 지도

| 파일 | 역할 |
|---|---|
| `train_phase2.py` | Phase2 학습 + 공유 `selection_score()` 헬퍼 |
| `train_phase3.py` | Phase3 학습, `PHASE3_CONFIG`로 config 교체 |
| `models/common.py` | `CoreRegister`, `PseudoSeqEncoder`, `DynamicRouting` |
| `models/phase2.py` / `phase3.py` | 두 모델 본체 (`--selftest` 지원) |
| `losses.py` | multi-task 손실 (BCE + MSE + entropy penalty) |
| `data_provider.py` | TSV → 인코딩 배치 (peptide/allele 캐시, DataLoader 미사용) |
| `seq_encoding.py` | BLOSUM62 peptide 23-dim + reduced allele 10-dim |
| `mhc_pseudo.py` / `build_real_pseudo.py` | allele 정규화 / 실서열 34-mer 생성 |
| `register_shift.py` | register-shift 실험 (`--model phase2\|phase3`) |
| `core_baseline.py` / `plot_core_calibration.py` | core 추적의 chance level과 calibration |
| `ablate_pseudo.py` | MHC branch ablation 4종 (재학습 불필요) |
| `diag_coupling.py` / `diag_routing_iters.py` | routing coupling 분산 분해 / 반복 재생 |
| `lomo.py` | leave-one-molecule-out |
| `ensemble.py` | alpha-sweep Phase2/Phase3 혼합 |
| `evaluate.py` | AUROC/AUPRC/Pearson r/MSE, pooled + per-allele |
| `summarize_probe.py` / `epoch_trace.py` | 프로브 trace 요약 |
| `netmhc2pan_make_input.py` / `_parse.py` | NetMHCIIpan 제출 입력 생성 / 결과 파싱 |
| `deprecated_placeholder_era/` | placeholder 시절 산출물 격리 (인용 금지) |
