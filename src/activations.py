# -*- coding: utf-8 -*-
"""
활성화 함수 모음.

[학생 구현 대상]
- ReLU.forward
- ReLU.backward
"""

import numpy as np

# -*- coding: utf-8 -*-
"""
파라미터 업데이트 규칙(optimizer) 모음.

[학생 구현 대상]
- SGD.update

[제공 코드 - 구현하지 않습니다]
- Adam
  학습 루프 smoke 검증에 사용할 수 있도록 제공합니다. 직접 구현하지 않습니다.
"""

import numpy as np


class SGD:
    """
    확률적 경사하강법(Stochastic Gradient Descent).

    가장 단순한 optimizer로, 각 파라미터를 gradient 반대 방향으로 lr만큼 이동시킵니다.

        param = param - lr * grad
    """
    def __init__(self, lr=0.01):
        self.lr = lr
    # 파라미터 키에서 학습률 곱하기 기울기 키를 곱한 값을 뺀다. 
    def update(self, params, grads):
        for key in params.keys():            
            params[key] -= self.lr * grads[key]

 

class Adam:
    """
    Adam Optimizer. (제공 코드 - 구현하지 않습니다)

    gradient의 이동평균(m)과 제곱의 이동평균(v)을 함께 사용해 파라미터마다
    학습률을 조절합니다. 이번 과제에서는 내부 수식을 구현하지 않습니다.
    """

    def __init__(self, lr=0.001, beta1=0.9, beta2=0.999, eps=1e-8):
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = {}
        self.v = {}
        self.t = 0

    def update(self, params, grads):
        if not self.m:
            for key, param in params.items():
                self.m[key] = np.zeros_like(param)
                self.v[key] = np.zeros_like(param)

        self.t += 1
        bias1 = 1.0 - self.beta1 ** self.t
        bias2 = 1.0 - self.beta2 ** self.t

        for key in params:
            grad = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1 - self.beta1) * grad
            self.v[key] = self.beta2 * self.v[key] + (1 - self.beta2) * (grad * grad)

            m_hat = self.m[key] / bias1
            v_hat = self.v[key] / bias2
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
#
class ReLU:
    """
    ReLU(Rectified Linear Unit) 활성화 함수.

    양수는 그대로 통과시키고 음수와 0은 0으로 막습니다.
    이 비선형성이 없으면 Affine을 여러 층 쌓아도 결국 하나의 선형 변환과 같아집니다.

    forward에서 만든 mask는 backward에서 "gradient를 어느 위치로 흘릴지" 결정합니다.
    """

    def __init__(self):
        self.mask = None

    def forward(self, x):
        """
        Args:
            x: 임의 shape의 입력 배열

        Returns:
            x와 같은 shape. x > 0인 위치만 원래 값을 유지하고 나머지는 0입니다.

        주의: 입력 배열 x를 직접 수정하지 마세요. 복사한 배열을 수정해 반환합니다.
        """
        # TODO 1: x <= 0 인 위치를 self.mask에 저장하세요. (backward에서 사용합니다)
        # mask에는 true, false가 표시됨. 
        self.mask = (x <= 0) 
        # TODO 2: x를 복사한 뒤 mask 위치 (x<=0) 를 0으로 만들어 반환하세요.
        out = x.copy()
        out[self.mask] = 0
        return out

    def backward(self, dout):
        """
        Args:
            dout: 다음 층에서 넘어온 gradient. forward 출력과 같은 shape입니다.

        Returns:
            ReLU 입력에 대한 gradient. forward 때 x <= 0이었던 위치는 0입니다.

        생각해 볼 점: 왜 forward의 mask를 그대로 재사용할 수 있을까요?
        """
        # TODO: forward에서 저장한 self.mask를 이용해 gradient가 흐를 위치만 남기세요. 
        # 순전파에서는 x를 막았다면, 이번에는 기울기(dout)을 막는다. 
        out = dout.copy()
        # mask에 true로 표시된 칸은 순전파 때 x <= 0이라서 relu 출력이 0이었다. 
        # 입력을 조금 바꿔도 출력(loss)에서도 0이라 loss에 영향을 주지 않으므로 기울기도 0이다. 
        out[self.mask] = 0
        return out
