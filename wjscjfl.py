import pandas as pd
from deep_translator import GoogleTranslator
from tqdm import tqdm
import re


def clean_text(text):
    """
    텍스트 내의 불필요한 기호나 줄바꿈, 특수문자 등을 1차적으로 정리합니다.
    """
    if not isinstance(text, str):
        return ""
    # 줄바꿈, 탭 제거
    text = re.sub(r'[\r\n\t]+', ' ', text)
    # 과도한 공백 제거
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def main():
    # ==========================================
    # 1. 설정 및 데이터 불러오기
    # ==========================================
    input_path = "source reviews/p5r_steam_reviews.csv"
    output_path = "p5r_reviews_preprocessed.csv"
    # output_path = "p5r_reviews_preprocessed_test.csv"

    print(f"[{input_path}] 파일을 불러오는 중...")
    df = pd.read_csv(input_path)

    # 💡 팁: 전체 데이터를 번역하면 시간이 매우 오래 걸릴 수 있습니다.
    # 처음 테스트할 때는 아래 주석을 풀고 500개 정도만 먼저 테스트해 보세요!
    # df = df.sample(n=500, random_state=42).reset_index(drop=True)

    print(f"총 데이터 개수: {len(df)}개")

    # ==========================================
    # 2. 필요한 컬럼 추출 및 라벨(Sentiment) 변환
    # ==========================================
    # 결측치(비어있는 리뷰) 제거
    df = df.dropna(subset=['review_text'])

    # 리뷰 텍스트 클리닝 (정규표현식 사용)
    df['review_text'] = df['review_text'].apply(clean_text)

    # 글자 수가 너무 적은 리뷰(예: "zz", "굿") 필터링 (최소 5자 이상만 남김)
    df = df[df['review_text'].str.len() >= 5]

    # voted_up 컬럼(True/False)을 Sentiment(1/0)로 변환
    df['Sentiment'] = df['voted_up'].astype(int)

    # 컬럼 이름 변경 (MobileBERT 코드에 맞추기 위해)
    df = df.rename(columns={'review_text': 'Text', 'language': 'Language'})

    # ==========================================
    # 3. 다국어 -> 영어 번역 (핵심 단계)
    # ==========================================
    print("\n[다국어 리뷰 영어 번역 시작]")
    translator = GoogleTranslator(source='auto', target='en')

    # tqdm을 pandas에 적용하여 진행률 표시줄(Progress bar) 활성화
    tqdm.pandas(desc="Translating")

    def translate_to_english(row):
        text = row['Text']
        lang = row['Language']

        # 이미 영어인 경우 번역 패스
        if lang == 'english':
            return text

        try:
            # Google 번역 API는 한 번에 5000자 제한이 있으므로 자르기
            if len(text) > 4900:
                text = text[:4900]
            return translator.translate(text)
        except Exception as e:
            # API 에러나 타임아웃 발생 시 None 반환 후 나중에 제거
            return None

    # 번역 수행 (시간이 꽤 소요됩니다)
    df['Text'] = df.progress_apply(translate_to_english, axis=1)

    # 번역 중 에러가 발생한 행(None) 제거
    df = df.dropna(subset=['Text'])

    # ==========================================
    # 4. 최종 데이터 저장
    # ==========================================
    # 'Language' 컬럼을 추가하여 저장
    final_df = df[['Text', 'Sentiment', 'Language']]

    print(f"\n전처리 완료! 최종 데이터 개수: {len(final_df)}개")

    # cp949 대신 utf-8-sig 로 저장해야 한글/특수문자가 깨지지 않습니다.
    final_df.to_csv(output_path, index=False, encoding='utf-8-sig')
    print(f"[{output_path}] 파일로 저장되었습니다. 이제 MobileBERT 코드에 넣어보세요!")


if __name__ == "__main__":
    main()