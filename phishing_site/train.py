"""
Random Forest 기반 피싱 웹사이트 탐지 모델 학습 코드

데이터:
  - data/phishing_dataset.csv (Kaggle 피싱 웹사이트 데이터셋)
    * 출처: https://www.kaggle.com/datasets/shashwatwork/web-page-phishing-detection-dataset
    * status 컬럼: 0 = legitimate (정상), 1 = phishing (피싱)

피처: 29개
  - URL 기반 피처 (12개): length_url, length_hostname, ip, nb_dots, etc.
  - 텍스트 분석 피처 (5개): shortest_word_host, longest_words_raw, etc.
  - HTML 기반 피처 (12개): nb_hyperlinks, ratio_intHyperlinks, Favicon, etc.

출력:
  - result/rf_29features.pkl (Random Forest 모델)
  - result/rf_29features_scaler.pkl (StandardScaler)
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
import joblib
import os

# 29개 피처 목록
FEATURE_NAMES = [
    'length_url', 'length_hostname', 'ip', 'nb_dots', 'nb_qm', 'nb_eq', 'nb_slash',
    'nb_www', 'ratio_digits_url', 'ratio_digits_host', 'tld_in_subdomain', 'prefix_suffix',
    'shortest_word_host', 'longest_words_raw', 'longest_word_path', 'phish_hints',
    'nb_hyperlinks', 'ratio_intHyperlinks', 'empty_title', 'domain_in_title', 'domain_age',
    'google_index', 'page_rank', 'nb_hyperlinks.1', 'ratio_intHyperlinks.1', 'empty_title.1',
    'Favicon', 'Request_URL', 'URL_of_Anchor', 'Links_in_tags', 'SFH', 'Iframe'
]


def load_and_preprocess_data(dataset_path='data/phishing_dataset.csv'):
    """
    데이터셋 로드 및 전처리

    Args:
        dataset_path: CSV 파일 경로

    Returns:
        X: 특징 데이터프레임 (29개 피처)
        y: 라벨 (0: 정상, 1: 피싱)
    """
    print("=" * 50)
    print("데이터 로드 중...")
    print("=" * 50)

    # 데이터 로드
    df = pd.read_csv(dataset_path)

    print(f"전체 데이터 개수: {len(df)}")
    print(f"컬럼 수: {len(df.columns)}")

    # 29개 피처 선택
    # 참고: Kaggle 데이터셋의 실제 컬럼명에 따라 매핑이 필요할 수 있음
    available_features = [f for f in FEATURE_NAMES if f in df.columns]

    if len(available_features) < len(FEATURE_NAMES):
        print(f"\n주의: {len(FEATURE_NAMES) - len(available_features)}개 피처가 데이터셋에 없습니다.")
        print(f"사용 가능한 피처: {len(available_features)}개")

    X = df[available_features]

    # 라벨 컬럼
    # Kaggle 데이터셋은 보통 'status' 또는 'label' 컬럼 사용
    if 'status' in df.columns:
        y = df['status']
    elif 'label' in df.columns:
        y = df['label']
    else:
        raise ValueError("라벨 컬럼을 찾을 수 없습니다. 'status' 또는 'label' 컬럼이 필요합니다.")

    print(f"\n클래스 분포:")
    print(y.value_counts())
    print(f"  0 (정상): {(y == 0).sum()}")
    print(f"  1 (피싱): {(y == 1).sum()}")

    return X, y


def train_random_forest_model(X_train, X_test, y_train, y_test):
    """
    Random Forest 모델 학습

    Args:
        X_train, X_test: 학습/테스트 특징
        y_train, y_test: 학습/테스트 라벨

    Returns:
        model: 학습된 Random Forest 모델
        scaler: 학습된 StandardScaler
        X_train_scaled: 스케일링된 학습 데이터
        X_test_scaled: 스케일링된 테스트 데이터
    """
    print("\n" + "=" * 50)
    print("데이터 스케일링 중...")
    print("=" * 50)

    # 데이터 정규화 (StandardScaler)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    print("✓ StandardScaler 적용 완료")

    print("\n" + "=" * 50)
    print("Random Forest 모델 학습 중...")
    print("=" * 50)

    # Random Forest 모델 생성 및 학습
    model = RandomForestClassifier(
        n_estimators=100,        # 트리 개수
        max_depth=20,            # 최대 깊이
        min_samples_split=10,    # 분할을 위한 최소 샘플 수
        min_samples_leaf=4,      # 리프 노드의 최소 샘플 수
        max_features='sqrt',     # 각 분할에서 고려할 최대 특징 수
        random_state=42,         # 재현성을 위한 시드
        n_jobs=-1,               # 모든 CPU 코어 사용
        class_weight='balanced', # 클래스 불균형 처리
        verbose=1                # 학습 진행 상황 출력
    )

    # 모델 학습
    model.fit(X_train_scaled, y_train)

    print("\n✓ 학습 완료!")

    return model, scaler, X_train_scaled, X_test_scaled


def evaluate_model(model, X_train, X_test, y_train, y_test, feature_names):
    """
    모델 평가

    Args:
        model: 학습된 모델
        X_train, X_test: 스케일링된 학습/테스트 데이터
        y_train, y_test: 학습/테스트 라벨
        feature_names: 피처 이름 리스트

    Returns:
        feature_importance: 피처 중요도 DataFrame
    """
    print("\n" + "=" * 50)
    print("모델 평가 중...")
    print("=" * 50)

    # 학습 데이터 평가
    y_train_pred = model.predict(X_train)
    train_accuracy = accuracy_score(y_train, y_train_pred)

    # 테스트 데이터 평가
    y_test_pred = model.predict(X_test)
    test_accuracy = accuracy_score(y_test, y_test_pred)

    # 상세 평가 지표
    precision = precision_score(y_test, y_test_pred)
    recall = recall_score(y_test, y_test_pred)
    f1 = f1_score(y_test, y_test_pred)

    print(f"\n학습 데이터 정확도: {train_accuracy:.4f}")
    print(f"테스트 데이터 정확도: {test_accuracy:.4f}")
    print(f"\n정밀도 (Precision): {precision:.4f}")
    print(f"재현율 (Recall): {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    print("\n혼동 행렬:")
    cm = confusion_matrix(y_test, y_test_pred)
    print(cm)
    print(f"  TN: {cm[0][0]}, FP: {cm[0][1]}")
    print(f"  FN: {cm[1][0]}, TP: {cm[1][1]}")

    print("\n분류 보고서:")
    print(classification_report(y_test, y_test_pred,
                                target_names=['Legitimate', 'Phishing']))

    # 특징 중요도
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)

    print("\n상위 10개 중요 피처:")
    print(feature_importance.head(10).to_string(index=False))

    return feature_importance


def save_model(model, scaler, model_dir='result'):
    """
    모델 및 스케일러 저장

    Args:
        model: 학습된 Random Forest 모델
        scaler: 학습된 StandardScaler
        model_dir: 저장 디렉토리
    """
    print("\n" + "=" * 50)
    print("모델 저장 중...")
    print("=" * 50)

    # 디렉토리 생성
    os.makedirs(model_dir, exist_ok=True)

    # 모델 저장
    model_path = os.path.join(model_dir, 'rf_29features.pkl')
    joblib.dump(model, model_path)
    print(f"✓ 모델 저장: {model_path}")

    # 스케일러 저장
    scaler_path = os.path.join(model_dir, 'rf_29features_scaler.pkl')
    joblib.dump(scaler, scaler_path)
    print(f"✓ 스케일러 저장: {scaler_path}")


def train():
    """
    메인 학습 파이프라인
    """
    print("=" * 50)
    print("피싱 사이트 탐지 모델 학습")
    print("=" * 50)

    # 1. 데이터 로드 및 전처리
    X, y = load_and_preprocess_data()

    # 2. Train/Test Split (80:20)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y  # 클래스 비율 유지
    )

    print(f"\n학습 데이터 크기: {len(X_train)}")
    print(f"테스트 데이터 크기: {len(X_test)}")

    # 3. 모델 학습
    model, scaler, X_train_scaled, X_test_scaled = train_random_forest_model(
        X_train, X_test, y_train, y_test
    )

    # 4. 모델 평가
    feature_importance = evaluate_model(
        model, X_train_scaled, X_test_scaled, y_train, y_test, X.columns.tolist()
    )

    # 5. 모델 저장
    save_model(model, scaler)

    print("\n" + "=" * 50)
    print("학습 완료!")
    print("=" * 50)

    return model, scaler, feature_importance


if __name__ == "__main__":
    train()
