"""PyTorch 기반 문자 단위 Seq2Seq 번역 모델을 정의하는 파일"""
# transformer 로 변경

import numpy as np
import torch
import torch.nn as nn
from src.config import PAD_TOKEN, MAX_OUTPUT_LEN

import torch.nn.functional as F
from src.config import D_MODEL, HEADS, DEPTH, N_MLP
# D_MODEL : 토큰을 몇차원 벡터로 표현할지
# HEADS : MULTI HEAD ATTENTION 개수
# DEPTH : Transformer block 층수
# N_MLP : FFNN 차원 몇배 늘릴지

class SelfAttention(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()

        self.d_model = d_model  # 128
        self.heads = heads      # 4

        self.WQ = nn.Linear(d_model, d_model * heads, bias=False)
        self.WK = nn.Linear(d_model, d_model * heads, bias=False)
        self.WV = nn.Linear(d_model, d_model * heads, bias=False)
        self.unifyheads = nn.Linear(heads * d_model, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, d_model = x.size()

        heads = self.heads

        queries = self.WQ(x).view(batch_size, seq_len, heads, d_model)\
                            .transpose(1, 2)\
                            .contiguous()\
                            .view(batch_size * heads, seq_len, d_model)

        keys = self.WK(x).view(batch_size, seq_len, heads, d_model)\
                        .transpose(1, 2)\
                        .contiguous()\
                        .view(batch_size * heads, seq_len, d_model)

        values = self.WV(x).view(batch_size, seq_len, heads, d_model)\
                            .transpose(1, 2)\
                            .contiguous()\
                            .view(batch_size * heads, seq_len, d_model)

        # 관련도 점수 구하기
        attention_scores = torch.bmm(queries, keys.transpose(1, 2)) / np.sqrt(d_model)

        # 관련도 확률
        attention_weights = F.softmax(attention_scores, dim=-1)

        # attention 가중치를 값에 곱하여 토큰 표현 계산
        out = torch.bmm(attention_weights, values).view(batch_size, heads, seq_len, d_model)

        # 다시 원래 순서에 가깝게 변경
        out = out.transpose(1, 2).contiguous().view(batch_size, seq_len, heads * d_model)

        return self.unifyheads(out)


class TransformerBlock(nn.Module):
    def __init__(self, d_model, heads):
        super().__init__()

        self.attention = SelfAttention(d_model, heads=heads)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)

        self.ff = nn.Sequential(
            nn.Linear(d_model, N_MLP * d_model),
            nn.ReLU(),
            nn.Linear(N_MLP * d_model, d_model)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_prime = self.attention(x)
        x = self.norm1(x + x_prime)
        x_prime = self.ff(x)
        return self.norm2(x + x_prime)


class Seq2SeqTranslator(nn.Module):
    def __init__(self, vocab_size=None, embed_size=None, hidden_size=None):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = D_MODEL

        self.token_embedding = nn.Embedding(vocab_size, D_MODEL, padding_idx=0)
        self.position_embedding = nn.Embedding(MAX_OUTPUT_LEN * 2, D_MODEL)
        self.blocks = nn.ModuleList([TransformerBlock(D_MODEL, HEADS) for _ in range(DEPTH)])

        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, source_idx, decoder_input_idx):
        batch_size = source_idx.size(0)

        x = torch.cat([source_idx, decoder_input_idx], dim=1)
        seq_len = x.size(1)

        positions = torch.arange(0, seq_len, device=x.device)
        positions = positions.unsqueeze(0).repeat(batch_size, 1)

        x = self.token_embedding(x) + self.position_embedding(positions)

        for block in self.blocks:
            x = block(x)

        logits = self.fc_out(x)
        source_len = source_idx.size(1)
        target_len = decoder_input_idx.size(1)
        logits = logits[:, :source_idx.size(1), :]

        return logits



#-----------------------------------------------------------------------------
# 기존 모델학습
# 인코더, 디코더, Seq2Seq -> Seq2Seq 로 합치기
#
# class Encoder(nn.Module):
#     """입력 문장을 읽어서 문장 전체 의미를 은닉 상태로 압축하는 인코더"""
#     def __init__(self, vocab_size, embed_size, hidden_size):
#         # 부모 클래스 (nn.module)의 초기화 기능을 실행 합니다. (부모 생성자 실행)
#         super().__init__()
#         # 문자 인덱스를 밀집 벡터로 변환하는 임베딩 계층입니다.
#         self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
#         # 순차 데이터를 처리하는 GRU 계층 입니다.
#         # Batch_first = True : 입력 텐서 형태를 [배치, 시간, 특성] 형식으로 사용하겠다는 의미
#         self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
#
#     def forward(self, source_idx):
#         # 정수 인덱스 문장을 임베딩 벡터 시퀀스로 변환하게 하는 작업
#         embedded = self.embedding(source_idx)
#         # GRU가 입력 문장을 순서대로 읽고, 마지막 은닉 상태를 생성합니다.
#         outputs, hidden = self.gru(embedded)
#         # 디코더는 주로 마지막 hidden 을 사용하므로 hidden을 반환합니다.
#         return hidden
#         # class encoder-------------------------------------------------------------------------
#
# class Decoder(nn.Module):
#     """인코더 은닉 상태를 기반으로 번역 문장을 한글자씩 생성하는 디코더"""
#     # 디코더는 입력, 출력층이 있음
#     def __init__(self, vocab_size, embed_size, hidden_size):
#         # 반드시 첫줄에 부모 생성자 호출
#         super().__init__()
#         # 출력 언어의 문자 인덱스를 벡터로 바꾸기위한 임베딩 계층
#         self.embedding = nn.Embedding(vocab_size, embed_size, padding_idx=0)
#         # 이전 글자와 이전 은닉 상태를 이용해 다음 은닉 상태를 계산하는 GRU 계층
#         self.gru = nn.GRU(embed_size, hidden_size, batch_first=True)
#         # GRU 출력 벡터를 전체 문자 사전 크기의 점수(logits)로 변환하는 선형 계층(=출력층)
#         self.fc = nn.Linear(hidden_size, vocab_size)
#
#     def forward(self, decoder_input_idx, hidden):
#         # 디코더 입력 글자 인덱스를 임베딩 벡터로 변환하는 작업
#         embedded = self.embedding(decoder_input_idx)
#         # 인코더에서 전달받은 hidden을 초기 상태로 사용해서 출력 시퀀스를 계산함
#         output, hidden = self.gru(embedded, hidden)
#         # 각 시점의 GRU 출력 벡터를 문자열 점수(logits)로 변환함
#         logits = self.fc(output)
#         # 학습에는 logits 가 필요하고 다음 단계 추론에는 hidden이 필요함
#         return logits, hidden
#     # class Decoder--------------------------------------------------------------------
#
# class Seq2SeqTranslator(nn.Module):
#     """인코더와 디코더를 하나로 묶는 전체 번역 모델입니다."""
#     def __init__(self, vocab_size, embed_size, hidden_size):
#         super().__init__()
#         # 입력 문장을 의미 벡터로 압축하는 인코더를 생성함
#         self.encoder = Encoder(vocab_size, embed_size, hidden_size)
#         # 의미 벡터로 부터 번역 문장을 생성하는 디코더를 생성함
#         self.decoder = Decoder(vocab_size, embed_size, hidden_size)
#
#     def forward(self, source_idx, decoder_input_idx):
#         # 인코더가 입력 문장을 읽고 마지막 은닉상태를 반환함
#         hidden = self.encoder(source_idx)
#         # 디코더가 정답 문장의 이전 글자들을 입력받아서 (hidden안에 있음)
#         # 다음 글자 점수를 예측함
#         logits, _ = self.decoder(decoder_input_idx, hidden)
#         # 예측한 문자별 점수 텐서를 반환함
#         return logits
