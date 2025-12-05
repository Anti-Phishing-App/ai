"""
단어 가중치 기반 보이스피싱 위험도 측정 모델 학습 코드

데이터:
  - data/KoBERT_dataset_v2.5.csv (보이스피싱 텍스트 데이터)
    * Label=0: 일반 대화
    * Label=1: 보이스피싱

학습 방법:
  - 형태소 분석 (KoNLPy Okt)
  - 단어별 빈도수 계산
  - 가중치 공식: 확률 = 1 + (빈도수 / 5000)

출력:
  - result/500_가중치.csv (상위 500개 보이스피싱 키워드)
  - result/type_token_가중치.csv (범죄 유형별 키워드)
    * type1: 대출사기형
    * type2: 수사기관사칭형
"""

import pandas as pd
from konlpy.tag import Okt
from collections import Counter
import os

# 형태소 분석기 초기화
okt = Okt()


def load_phishing_dataset(csv_path='data/KoBERT_dataset_v2.5.csv'):
    """
    보이스피싱 데이터셋 로드

    Args:
        csv_path: 데이터셋 CSV 파일 경로

    Returns:
        phishing_texts: 보이스피싱 텍스트 리스트 (Label=1)
        type1_texts: 대출사기형 보이스피싱 텍스트
        type2_texts: 수사기관사칭형 보이스피싱 텍스트
    """
    print("=" * 50)
    print("데이터 로드 중...")
    print("=" * 50)

    df = pd.read_csv(csv_path)

    # Label=1인 보이스피싱 텍스트만 추출
    phishing_df = df[df['Label'] == 1]

    print(f"전체 데이터 개수: {len(df)}")
    print(f"보이스피싱 데이터 개수: {len(phishing_df)}")

    phishing_texts = phishing_df['Transcript'].tolist()

    # 범죄 유형별 분류 (키워드 기반)
    type1_keywords = ['대출', '금리', '상환', '카드', '한도', '신용', '이자', '연체', '채무']
    type2_keywords = ['경찰', '검찰', '수사', '조사', '사건', '피해', '형사', '범죄', '가압류', '압수']

    type1_texts = []
    type2_texts = []

    for text in phishing_texts:
        if any(keyword in text for keyword in type1_keywords):
            type1_texts.append(text)
        elif any(keyword in text for keyword in type2_keywords):
            type2_texts.append(text)

    print(f"대출사기형 데이터: {len(type1_texts)}")
    print(f"수사기관사칭형 데이터: {len(type2_texts)}")

    return phishing_texts, type1_texts, type2_texts


def extract_morphemes(texts):
    """
    텍스트에서 형태소 추출

    Args:
        texts: 텍스트 리스트

    Returns:
        word_list: (단어, 형태소) 튜플 리스트
    """
    print("\n형태소 분석 중...")

    word_list = []

    for i, text in enumerate(texts):
        if i % 100 == 0:
            print(f"  진행: {i}/{len(texts)}")

        # 형태소 분석 (명사와 부사만 추출)
        morphs = okt.pos(text)

        # 2글자 이상의 명사(Noun)와 부사(Adverb)만 추출
        filtered_words = [
            (word, pos) for word, pos in morphs
            if len(word) > 1 and pos in ['Noun', 'Adverb']
        ]

        word_list.extend(filtered_words)

    print(f"  완료: {len(texts)}/{len(texts)}")
    print(f"추출된 총 단어 개수: {len(word_list)}")

    return word_list


def calculate_word_weights(word_list, top_n=500):
    """
    단어별 빈도수 계산 및 가중치 변환

    공식: 확률(가중치) = 1 + (빈도수 / 5000)

    Args:
        word_list: (단어, 형태소) 튜플 리스트
        top_n: 상위 N개 단어 선택

    Returns:
        weight_df: 단어, 형태소, 빈도수, 확률 DataFrame
    """
    print("\n" + "=" * 50)
    print("단어 빈도수 계산 및 가중치 변환 중...")
    print("=" * 50)

    # 단어별 빈도수 카운트
    word_counter = Counter([word for word, pos in word_list])
    pos_dict = {word: pos for word, pos in word_list}

    # 빈도수 상위 N개 선택
    most_common = word_counter.most_common(top_n)

    # DataFrame 생성
    data = []
    for word, freq in most_common:
        pos = pos_dict.get(word, 'Noun')

        # 가중치(확률) 계산 공식
        probability = 1 + (freq / 5000)

        data.append({
            '단어': word,
            '형태소': pos,
            '빈도수': freq,
            '확률': round(probability, 4)
        })

    weight_df = pd.DataFrame(data)

    print(f"\n상위 10개 단어:")
    print(weight_df.head(10))
    print(f"\n최고 빈도수: {weight_df['빈도수'].max()}")
    print(f"최저 빈도수: {weight_df['빈도수'].min()}")
    print(f"평균 빈도수: {weight_df['빈도수'].mean():.2f}")

    return weight_df


def calculate_type_weights(type1_texts, type2_texts, top_n=500):
    """
    범죄 유형별 단어 가중치 계산

    Args:
        type1_texts: 대출사기형 텍스트
        type2_texts: 수사기관사칭형 텍스트
        top_n: 각 유형별 상위 N개 단어

    Returns:
        type_weight_df: 유형별 단어, 빈도수, 확률 DataFrame
    """
    print("\n" + "=" * 50)
    print("범죄 유형별 가중치 계산 중...")
    print("=" * 50)

    # Type1 (대출사기형) 형태소 추출
    print("\n[Type1] 대출사기형 분석 중...")
    type1_morphs = extract_morphemes(type1_texts)
    type1_counter = Counter([word for word, pos in type1_morphs])
    type1_most_common = type1_counter.most_common(top_n)

    # Type2 (수사기관사칭형) 형태소 추출
    print("\n[Type2] 수사기관사칭형 분석 중...")
    type2_morphs = extract_morphemes(type2_texts)
    type2_counter = Counter([word for word, pos in type2_morphs])
    type2_most_common = type2_counter.most_common(top_n)

    # DataFrame 생성
    data = []
    max_len = max(len(type1_most_common), len(type2_most_common))

    for i in range(max_len):
        row = {}

        # Type1 데이터
        if i < len(type1_most_common):
            word1, freq1 = type1_most_common[i]
            prob1 = 1 + (freq1 / 5000)
            row['type1_단어'] = word1
            row['type1_빈도수'] = freq1
            row['type1_확률'] = round(prob1, 4)
        else:
            row['type1_단어'] = ''
            row['type1_빈도수'] = 0
            row['type1_확률'] = 1.0

        # Type2 데이터
        if i < len(type2_most_common):
            word2, freq2 = type2_most_common[i]
            prob2 = 1 + (freq2 / 5000)
            row['type2_단어'] = word2
            row['type2_빈도수'] = freq2
            row['type2_확률'] = round(prob2, 4)
        else:
            row['type2_단어'] = ''
            row['type2_빈도수'] = 0
            row['type2_확률'] = 1.0

        data.append(row)

    type_weight_df = pd.DataFrame(data)

    print("\n[Type1] 대출사기형 상위 5개:")
    print(type_weight_df[['type1_단어', 'type1_빈도수', 'type1_확률']].head())

    print("\n[Type2] 수사기관사칭형 상위 5개:")
    print(type_weight_df[['type2_단어', 'type2_빈도수', 'type2_확률']].head())

    return type_weight_df


def save_weights(weight_df, type_weight_df, output_dir='result'):
    """
    가중치 파일 저장

    Args:
        weight_df: 전체 단어 가중치
        type_weight_df: 유형별 단어 가중치
        output_dir: 저장 디렉토리
    """
    print("\n" + "=" * 50)
    print("가중치 파일 저장 중...")
    print("=" * 50)

    os.makedirs(output_dir, exist_ok=True)

    # 500_가중치.csv 저장
    weight_path = os.path.join(output_dir, '500_가중치.csv')
    weight_df.to_csv(weight_path, index=False, encoding='utf-8-sig')
    print(f"✓ 전체 가중치 저장: {weight_path}")

    # type_token_가중치.csv 저장
    type_weight_path = os.path.join(output_dir, 'type_token_가중치.csv')
    type_weight_df.to_csv(type_weight_path, index=False, encoding='utf-8-sig')
    print(f"✓ 유형별 가중치 저장: {type_weight_path}")


def train():
    """
    메인 학습 파이프라인
    """
    print("=" * 50)
    print("단어 가중치 모델 학습 시작")
    print("=" * 50)

    # 1. 데이터 로드
    phishing_texts, type1_texts, type2_texts = load_phishing_dataset()

    # 2. 전체 보이스피싱 데이터에서 형태소 추출
    print("\n" + "=" * 50)
    print("전체 보이스피싱 데이터 분석 중...")
    print("=" * 50)
    word_list = extract_morphemes(phishing_texts)

    # 3. 단어별 가중치 계산 (상위 500개)
    weight_df = calculate_word_weights(word_list, top_n=500)

    # 4. 범죄 유형별 가중치 계산
    type_weight_df = calculate_type_weights(type1_texts, type2_texts, top_n=500)

    # 5. 가중치 파일 저장
    save_weights(weight_df, type_weight_df)

    print("\n" + "=" * 50)
    print("학습 완료!")
    print("=" * 50)

    # 통계 출력
    print("\n=== 학습 통계 ===")
    print(f"총 단어 수: {len(weight_df)}")
    print(f"최고 빈도수: {weight_df['빈도수'].max()}")
    print(f"최저 빈도수: {weight_df['빈도수'].min()}")
    print(f"평균 빈도수: {weight_df['빈도수'].mean():.2f}")
    print(f"최고 확률: {weight_df['확률'].max()}")
    print(f"최저 확률: {weight_df['확률'].min()}")


if __name__ == "__main__":
    train()
