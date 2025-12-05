"""
KoBERT 보이스피싱 탐지 모델 학습 코드

데이터: data/KoBERT_dataset_v2.5.csv
모델 저장: result/train.pt
"""

from kobert.utils.utils import get_tokenizer
from kobert.pytorch_kobert import get_pytorch_kobert_model

from transformers import AdamW
from transformers.optimization import get_cosine_schedule_with_warmup

import torch
from torch import nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import gluonnlp as nlp
import numpy as np
import pandas as pd
from tqdm import tqdm

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

import os
from time import time


# BERTDataset 클래스
class BERTDataset(Dataset):
    def __init__(self, dataset, sent_idx, label_idx, bert_tokenizer, max_len, pad, pair):
        transform = nlp.data.BERTSentenceTransform(
            bert_tokenizer, max_seq_length=max_len, pad=pad, pair=pair)

        self.sentences = [transform([i[sent_idx]]) for i in dataset]
        self.labels = [np.int32(i[label_idx]) for i in dataset]

    def __getitem__(self, i):
        return (self.sentences[i] + (self.labels[i], ))

    def __len__(self):
        return (len(self.labels))


# BERTClassifier 모델
class BERTClassifier(nn.Module):
    def __init__(self, bert, hidden_size=768, num_classes=2, dr_rate=None):
        super(BERTClassifier, self).__init__()
        self.bert = bert
        self.dr_rate = dr_rate

        self.classifier = nn.Linear(hidden_size, num_classes)
        if dr_rate:
            self.dropout = nn.Dropout(p=dr_rate)

    def gen_attention_mask(self, token_ids, valid_length):
        attention_mask = torch.zeros_like(token_ids)
        for i, v in enumerate(valid_length):
            attention_mask[i][:v] = 1
        return attention_mask.float()

    def forward(self, token_ids, valid_length, segment_ids):
        attention_mask = self.gen_attention_mask(token_ids, valid_length)

        _, pooler = self.bert(
            input_ids=token_ids,
            token_type_ids=segment_ids.long(),
            attention_mask=attention_mask.float().to(token_ids.device)
        )

        if self.dr_rate:
            out = self.dropout(pooler)
        else:
            out = pooler

        return self.classifier(out)


def calc_accuracy(X, Y):
    """모델 정확도 계산"""
    max_vals, max_indices = torch.max(X, 1)
    train_acc = (max_indices == Y).sum().data.cpu().numpy() / max_indices.size()[0]
    return train_acc


def train():
    print("=" * 50)
    print("KoBERT 보이스피싱 탐지 모델 학습 시작")
    print("=" * 50)

    # 디바이스 설정
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 데이터 로드
    print("\n데이터 로드 중...")
    dataset = pd.read_csv('data/KoBERT_dataset_v2.5.csv').sample(frac=1.0)

    # 라벨: 0 - 일반 음성, 1 - 보이스피싱 음성
    dataset_tsv = []
    for text, label in zip(dataset['Transcript'], dataset['Label']):
        data = [text, str(label)]
        dataset_tsv.append(data)

    # Train/Val Split
    train_set, val_set = train_test_split(
        dataset_tsv,
        test_size=0.2,
        random_state=42,
        shuffle=True
    )

    print(f"Train set size: {len(train_set)}")
    print(f"Validation set size: {len(val_set)}")

    # 하이퍼파라미터 설정
    max_len = 64
    batch_size = 32
    warmup_ratio = 0.1
    num_epochs = 10
    max_grad_norm = 1
    log_interval = 200
    learning_rate = 5e-5

    print(f"\n하이퍼파라미터:")
    print(f"  max_len: {max_len}")
    print(f"  batch_size: {batch_size}")
    print(f"  num_epochs: {num_epochs}")
    print(f"  learning_rate: {learning_rate}")

    # KoBERT 모델 및 Vocab 로드
    print("\nKoBERT 모델 로드 중...")
    bertmodel, vocab = get_pytorch_kobert_model()

    # 토크나이저 설정
    tokenizer = get_tokenizer()
    tok = nlp.data.BERTSPTokenizer(tokenizer, vocab, lower=False)

    # 데이터셋 토큰화
    print("데이터셋 토큰화 중...")
    train_set = BERTDataset(train_set, 0, 1, tok, max_len, True, False)
    val_set = BERTDataset(val_set, 0, 1, tok, max_len, True, False)

    # DataLoader 생성
    train_dataloader = DataLoader(train_set, batch_size=batch_size, num_workers=2)
    val_dataloader = DataLoader(val_set, batch_size=batch_size, num_workers=2)

    # 모델 초기화
    print("\n모델 초기화 중...")
    model = BERTClassifier(bertmodel, dr_rate=0.4).to(device)

    # Optimizer 설정
    no_decay = ['bias', 'LayerNorm.weight']
    optimizer_grouped_parameters = [
        {
            'params': [p for n, p in model.named_parameters() if not any(nd in n for nd in no_decay)],
            'weight_decay': 0.01
        },
        {
            'params': [p for n, p in model.named_parameters() if any(nd in n for nd in no_decay)],
            'weight_decay': 0.0
        }
    ]

    optimizer = AdamW(optimizer_grouped_parameters, lr=learning_rate)
    loss_fn = nn.CrossEntropyLoss()

    # 학습률 스케줄러
    t_total = len(train_dataloader) * num_epochs
    warmup_step = int(t_total * warmup_ratio)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_step,
        num_training_steps=t_total
    )

    # 학습 시작
    print("\n" + "=" * 50)
    print("학습 시작")
    print("=" * 50)

    start_time = time()

    for e in range(num_epochs):
        train_acc = 0.0

        # 학습 모드
        model.train()
        for batch_id, (token_ids, valid_length, segment_ids, label) in tqdm(
            enumerate(train_dataloader),
            total=len(train_dataloader),
            desc=f"Epoch {e+1}/{num_epochs}"
        ):
            optimizer.zero_grad()

            token_ids = token_ids.long().to(device)
            segment_ids = segment_ids.long().to(device)
            valid_length = valid_length
            label = label.long().to(device)

            # Forward pass
            out = model(token_ids, valid_length, segment_ids)
            loss = loss_fn(out, label)

            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            scheduler.step()

            # Accuracy 계산
            train_acc += calc_accuracy(out, label)

            if batch_id % log_interval == 0:
                print(f"  batch {batch_id+1} | loss: {loss.data.cpu().numpy():.4f} | acc: {train_acc / (batch_id+1):.4f}")

        epoch_acc = train_acc / (batch_id + 1)
        print(f"Epoch {e+1} 완료 | Train Accuracy: {epoch_acc:.4f}")

    # 모델 저장
    os.makedirs('result', exist_ok=True)
    model_path = 'result/train.pt'
    torch.save(model.state_dict(), model_path)

    run_time = time() - start_time

    print("\n" + "=" * 50)
    print("학습 완료!")
    print("=" * 50)
    print(f"총 학습 시간: {run_time:.2f}초")
    print(f"모델 저장 위치: {model_path}")


if __name__ == "__main__":
    train()
