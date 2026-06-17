import time
import pandas as pd
import requests


def get_steam_reviews(appid, max_reviews=1000):
    """스팀 API를 활용해 특정 AppID의 리뷰 데이터(텍스트, 언어, 추천 여부 등)를 수집합니다."""
    url = f"https://store.steampowered.com/appreviews/{appid}"

    # API 요청을 위한 기본 파라미터 설정
    params = {
        "json": 1,
        "filter": "recent", # 최신 리뷰 순 (또는 'all', 'updated')
        "language": "all", # ★ 중요: 모든 언어권의 리뷰를 수집하기 위해 'all' 지정
        "day_range": 9223372036854775807, # 전체 기간 데이터를 가져오기 위한 최대값
        "review_type": "all", # 구매 방식 상관없이 전체 수집 (purchase, total 등)
        "purchase_type": "all",
        "num_per_page": 100, # 한 페이지당 가져올 리뷰 수 (최대 100)
    }

    reviews_list = []
    cursor = "*" # 다음 페이지로 넘어가기 위한 커서 초기화
    total_fetched = 0

    print(f"AppID {appid}에 대한 리뷰 수집을 시작합니다... (목표: 최대 {max_reviews}개)")

    while total_fetched < max_reviews:
        params["cursor"] = cursor
        try:
            response = requests.get(url, params=params, timeout=10)
            if response.status_code != 200:
                print(f"오류 발생 (Status Code: {response.status_code})")
                break

            data = response.json()

            # 수집된 리뷰가 없으면 반복 종료
            if "reviews" not in data or not data["reviews"]:
                print("더 이상 가져올 리뷰가 없습니다.")
                break

            for review in data["reviews"]:
                # 분석에 필요한 핵심 데이터만 추출
                review_data = {
                    "review_id": review.get("recommendationid"),
                    "language": review.get("language"), # 언어권 정보 (e.g., 'english', 'korean', 'schinese')
                    "review_text": review.get("review"), # 리뷰 원문 텍스트
                    "voted_up": review.get("voted_up"), # True=추천(긍정), False=비추천(부정)
                    "votes_up_count": review.get("votes_up"), # 다른 유저들이 '유용함'을 누른 횟수
                    "playtime_forever": review.get("author", {}).get(
                        "playtime_forever", 0
                    ), # 총 플레이 시간(분 단위)
                }
                reviews_list.append(review_data)

            total_fetched = len(reviews_list)
            print(f"현재까지 {total_fetched}개의 리뷰 수집 완료...")

            # 다음 페이지 포인터 업데이트
            next_cursor = data.get("cursor")
            if cursor == next_cursor: # 커서가 변하지 않으면 무한 루프 방지를 위해 종료
                break
            cursor = next_cursor

            # 스팀 서버 부하 방지 및 차단 예방을 위한 디레이 (Rate Limiting 우회)
            time.sleep(1.5)

        except Exception as e:
            print(f"네트워크 오류 또는 파싱 에러 발생: {e}")
            break

    # 데이터프레임으로 변환 후 타겟 수만큼 슬라이싱
    df = pd.DataFrame(reviews_list)
    return df.head(max_reviews)


# --- 스크립트 실행 ---
if __name__ == "__main__":
    P5R_APP_ID = 1687950 # 페르소나 5 로열의 Steam AppID
    TARGET_COUNT = 200000 # 수집하고 싶은 리뷰 총 개수 설정

    df_reviews = get_steam_reviews(P5R_APP_ID, max_reviews=TARGET_COUNT)

    # 수집 결과 확인 및 저장
    if not df_reviews.empty:
        print("\n--- 수집된 데이터 샘플 ---")
        print(df_reviews[["language", "voted_up", "review_text"]].head())

        # 언어권별 데이터 수 집계 출력
        print("\n--- 언어권별 수집된 리뷰 분포 ---")
        print(df_reviews["language"].value_counts())

        # CSV 파일로 저장 (인코딩은 다국어 보존을 위해 utf-8-sig 사용)
        output_filename = "p5r_steam_reviews.csv"
        df_reviews.to_csv(output_filename, index=False, encoding="utf-8-sig")
        print(f"\n성공적으로 '{output_filename}' 파일로 저장되었습니다.")
    else:
        print("수집된 리뷰 데이터가 없습니다.")