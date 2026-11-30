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
