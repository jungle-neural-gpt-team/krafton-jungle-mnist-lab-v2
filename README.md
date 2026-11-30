# 1. 무엇을 구현했나

딥러닝 프레임워크 없이 NumPy만으로 2층 신경망을 만들어 MNIST 손글씨 숫자를 분류했습니다. 

직접 구현한 것은 Affine, ReLU, SoftmaxWithLoss의 forward와 backward, 그리고 SGD 갱신과 이 넷을 잇는 학습 루프 train()입니다.

전체 테스트 36개를 통과했고, MNIST에서 10 epoch 학습해 테스트 정확도 97.05%를 확인했습니다.

| 항목 | 결과 |
| --- | --- |
| 전체 테스트 (`pytest tests/`) | 36 passed |
| Gradient Check | 통과 |
| 학습 설정 | SGD, 학습률 0.1, 배치 128, 10 epoch |
| loss | 학습 전 2.44 → 첫 epoch 0.4561 → 마지막 epoch 0.0903 |
| 테스트 정확도 | 97.05% |
| 테스트 이미지 10장 예측 | 학습 전 1장 정답 → 학습 후 9장 정답 |

# 2. 전체 흐름

```mermaid
flowchart TB
    subgraph FWD["첫째, Forward"]
        direction LR
        X["입력<br/>(B, 784)"] --> A1["Affine1<br/>W1 (784, 128)"]
        A1 -- "(B, 128)" --> R["ReLU"]
        R -- "(B, 128)" --> A2["Affine2<br/>W2 (128, 10)"]
        A2 --> O["클래스 점수 logits<br/>(B, 10)"]
    end

    subgraph LOSS["둘째, Loss"]
        direction LR
        S["SoftmaxWithLoss<br/>logits → 확률 (B, 10)"] --> CE["정답 칸 확률에<br/>마이너스 로그, 평균"]
        CE --> L["손실 하나<br/>(스칼라)"]
    end

    subgraph BWD["셋째, Backward"]
        direction RL
        SB["출력층<br/>SoftmaxWithLoss"] --> A2B["Affine2<br/>dW2 (128, 10)<br/>db2 (10,)"]
        A2B --> RB["ReLU"]
        RB --> A1B["Affine1<br/>dW1 (784, 128)<br/>W1과 같은 shape<br/>db1 (128,)"]
    end

    subgraph UPD["넷째, Update"]
        direction LR
        SGD["SGD<br/>W − 학습률 × dW<br/>제자리에서 빼기"] --> SH["같은 배열을 보는<br/>Affine 층에 바로 반영"]
        SH --> N["다음 미니배치는<br/>갱신된 가중치로 계산<br/>(10 epoch 반복)"]
    end

    FWD --> LOSS
    LOSS --> BWD
    BWD --> UPD

    classDef fwd fill:#e3efff,stroke:#2f6db5,color:#000
    classDef los fill:#f3e8ff,stroke:#7b4bb5,color:#000
    classDef bwd fill:#ffebe3,stroke:#c0532f,color:#000
    classDef upd fill:#e5f5e6,stroke:#2f7d32,color:#000
    classDef dat fill:#f3f3f3,stroke:#888,color:#000
    class A1,R,A2,O fwd
    class S,CE,L los
    class SB,A2B,RB,A1B bwd
    class SGD,SH,N upd
    class X dat
```

# 3. 질문

## 1) logits와 확률은 어떻게 다른가?

| 구분 | logits | 확률 |
| --- | --- | --- |
| 어디서 나오나 | Affine2의 출력 | logits를 Softmax에 넣은 결과 |
| shape | (B, 10) | (B, 10) |
| 값의 범위 | 제한 없음 (음수, 큰 수 가능) | 0 ~ 1 |
| 한 행(이미지 한 장) 10개의 합 | 1이 아님 | 항상 1 |
| 뜻 | 각 숫자에 대한 점수 | 각 숫자일 확률 |
| 코드 위치 | `src/network.py` forward 반환값 | `src/losses.py` SoftmaxWithLoss.forward 53~55줄 |

## 2) dx의 전체 합이 0에 가까운 이유는?

```mermaid
flowchart LR
    S1["① 확률 한 행<br/>(이미지 한 장, 10칸)<br/>10칸의 합 = 1"] --> S2["② 정답 칸에서만<br/>1을 뺌"]
    S2 --> S3["③ 한 행의 합<br/>1 − 1 = 0"]
    S3 --> S4["④ B로 나눔<br/>0 ÷ B = 0"]
    S4 --> S5["⑤ 모든 행이 0<br/>dx 전체 합 = 0"]
    S5 --> S6["⑥ 소수 계산 오차 때문에<br/>정확히 0이 아니라<br/>0에 가까움"]

    classDef st fill:#ffebe3,stroke:#c0532f,color:#000
    classDef end1 fill:#e5f5e6,stroke:#2f7d32,color:#000
    class S1,S2,S3,S4,S5 st
    class S6 end1
```

## 3) 왜 Forward → Loss → Backward → Update 순서인가?

```mermaid
flowchart LR
    F["① Forward<br/>필요: 입력, W, b<br/>만듦: logits (B, 10)"] -- "logits" --> L["② Loss<br/>필요: logits, 정답<br/>만듦: 확률, loss"]
    L -- "확률" --> B["③ Backward<br/>필요: 확률,<br/>forward에서 저장한 값<br/>만듦: dW, db"]
    B -- "dW, db" --> U["④ Update<br/>필요: dW, db<br/>만듦: 갱신된 W, b"]
    U -. "갱신된 W, b로<br/>다음 미니배치" .-> F

    classDef f fill:#e3efff,stroke:#2f6db5,color:#000
    classDef l fill:#f3e8ff,stroke:#7b4bb5,color:#000
    classDef b fill:#ffebe3,stroke:#c0532f,color:#000
    classDef u fill:#e5f5e6,stroke:#2f7d32,color:#000
    class F f
    class L l
    class B b
    class U u
```

# 4. 코드 받아서 실행하기

모든 명령은 프로젝트 루트(`README.md`가 있는 폴더)에서 실행합니다.

### 1) 코드 받기

```bash
git clone https://github.com/jungle-neural-gpt-team/krafton-jungle-mnist-lab-v2.git
cd krafton-jungle-mnist-lab-v2
```

### 2) 환경 만들기 (Python 3.12, Conda)

1. [Miniconda](https://docs.conda.io/en/latest/miniconda.html)를 설치합니다. Mac은 Apple Silicon이면 `arm64`, Intel이면 `x86_64` 설치 파일을 고릅니다.
2. 터미널을 엽니다. Windows는 시작 메뉴에서 **Anaconda Prompt (miniconda3)** 를 엽니다.
3. 가상환경을 만들고 패키지를 설치합니다.

```bash
conda create -n mnist-nn python=3.12 -y
conda activate mnist-nn
pip install -r requirements.txt
```

Windows PowerShell에서 `conda activate`가 동작하지 않으면 `conda init powershell`을 실행한 뒤 터미널을 다시 엽니다.

### 3) 데이터 받기

```bash
python download_mnist.py
```

MNIST가 `data/mnist.npz`에 저장됩니다. 노트북이나 `load_mnist()`를 처음 실행할 때도 파일이 없으면 자동으로 내려받습니다. `data/mnist.npz`는 `.gitignore`에 있어 커밋되지 않습니다.

### 4) 테스트 실행

```bash
pytest tests/ -v
python tools/selfcheck.py --all
```

전체 36개 테스트가 통과하고, selfcheck에서 gradient check까지 통과하면 정상입니다.

### 5) MNIST 학습 실행

1. VS Code 또는 Jupyter에서 `mnist_lab.ipynb`를 엽니다.
2. 커널을 `mnist-nn` 가상환경으로 고릅니다.
3. 셀을 맨 위부터 차례로 실행합니다.

baseline 설정(SGD, 학습률 0.1, 배치 128, 10 epoch)으로 학습하면 loss가 줄어드는 출력과 테스트 정확도를 볼 수 있습니다. 저희 실행에서는 테스트 정확도 97.05%였습니다.

Colab에서는 `mnist_lab.ipynb`를 열고 맨 위 환경설정 셀을 실행하면 저장소 URL을 묻습니다. `https://github.com/jungle-neural-gpt-team/krafton-jungle-mnist-lab-v2`를 입력하고, token 입력란은 공개 저장소라면 Enter로 넘어갑니다.
