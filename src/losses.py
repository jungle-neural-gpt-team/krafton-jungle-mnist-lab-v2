# -*- coding: utf-8 -*-
"""
출력층과 손실 함수.

[학생 구현 대상]
- SoftmaxWithLoss.forward
- SoftmaxWithLoss.backward

Softmax와 Cross Entropy를 하나의 층으로 묶었습니다.
따로 미분하면 Softmax의 Jacobian이 복잡해지지만, 묶으면 gradient가 (확률 - 정답)으로 단순해집니다.
"""

import numpy as np


class SoftmaxWithLoss:
    """
    Softmax + Cross Entropy 출력층.

    forward는 모델이 낸 logits와 정답 레이블을 함께 받아 손실 하나(스칼라)를 반환합니다.
    backward는 인자를 받지 않습니다. forward에서 저장해 둔 확률과 정답만으로 gradient를
    만들 수 있기 때문입니다.
    """

    def __init__(self):
        self.y_prob = None
        self.y_true = None

    def forward(self, logits, y_true):
        """
        Args:
            logits: (batch_size, num_classes) 모델의 마지막 Affine 출력. 확률이 아닙니다.
            y_true: (batch_size,) 정답 레이블. 0~9 정수입니다.

        Returns:
            batch 평균 cross entropy 손실 (스칼라)

        구현 순서:
            1) 수치 안정성을 위해 각 행에서 그 행의 최댓값을 뺍니다.
               (그래도 softmax 결과는 수학적으로 동일합니다. 왜 그런지 생각해 보세요.)
            2) exp를 취하고 행 방향 합으로 나눠 확률을 만듭니다. 각 행의 합은 1이 됩니다.
            3) 확률을 self.y_prob에, 정답을 self.y_true에 저장합니다. backward에서 씁니다.
            4) 정답 클래스 확률의 log를 취해 부호를 바꾸고 batch 평균을 냅니다.
               log(0)을 피하려면 np.clip(확률, 1e-7, 1.0)처럼 아주 작은 하한을 둡니다.
               주의: log(확률 + 1e-7)처럼 더하는 방식은 backward 식과 미세하게 달라져
               gradient check(허용 상대 오차 1e-6)가 1e-5 수준의 오차로 실패할 수 있습니다.

        힌트: 정답 클래스 확률만 골라내려면 y_prob[np.arange(batch_size), y_true]를 씁니다.

        검증: 모든 logits가 0이면 확률이 모두 1/10이므로 손실은 ln(10) = 2.3026 이 됩니다.
        """
        # TODO: 위 1~4 순서대로 구현하세요.
        batch_size = logits.shape[0]
        #1 최댓값을 구해서 행마다 뺀다. 가장 큰 값을 0으로 만든다.
        shifted = logits - np.max(logits, axis=1, keepdims=True)
        #2 exp를 해서 모든 칸을 양수로 만들고, 0과 1 사이로 만든다. 
        exp_vals = np.exp(shifted)
        #3 각 칸에 대해 (행 방향) 합으로 나눠서 확률을 만든다. 
        y_prob = exp_vals / np.sum(exp_vals, axis=1, keepdims=True) 
        #4 확률을 self.y_prob에 , 정답을 self.y_true에 저장한다. 
        self.y_prob = y_prob
        self.y_true = y_true
        #5 정답 클래스 확률을 구한다.  
        correct_prob = np.clip(y_prob[np.arange(batch_size), y_true], 1e-7, 1.0)
        #6 log를 취하고, 부호를 바꾸고, batch평균을 낸다. 손실을 구하기 위함이다. 
        # 변수 정의를 추가했다. 
        loss = -np.mean(np.log(correct_prob))
        return loss

    def backward(self):
        """
        Returns:
            dx: (batch_size, num_classes) logits에 대한 gradient

        Softmax와 Cross Entropy를 묶으면 gradient는 다음과 같이 단순해집니다.

            dx = (예측 확률 - 정답 one-hot) / batch_size

        구현 순서:
            1) self.y_prob를 복사합니다. (원본을 수정하면 안 됩니다)
            2) 각 샘플의 정답 클래스 위치에서 1을 뺍니다.
            3) batch_size로 나눕니다. forward에서 batch 평균을 냈으므로 여기서도 나눠야 합니다.

        검증: dx의 전체 합은 0에 가까워야 합니다. 왜 그런지 설명할 수 있어야 합니다.
        """
        # TODO: 위 1~3 순서대로 구현하세요.
        #1 원본 확률표를 복사하고, batch_size는 지역변수라 사라졌으니 다시 구한다. 
        copied_y_prob = self.y_prob.copy()
        batch_size = self.y_prob.shape[0]
        #2 각 행의 정답 칸에서 1 (목표 100%)을 뺀다. 나머지 칸은 목표가 0% 라서 그대로 둔다.  
        # 예를 들어서 정답 확률이 30%가 나왔을때 100%를 빼면, 정답에서 비껴난 확률을 구할 수 있게 된다. 
        copied_y_prob[np.arange(batch_size), self.y_true] -= 1        
        missed_prob = copied_y_prob 
        #3 forward에서 로스를 배치 평균으로 냈으므로 여기서도 배치 사이즈로 나눈다. 
        # 이것이 Logits에 대한 미분값 (기울기) 이다. 
        dx = missed_prob / batch_size
        return dx
         