import os
import re
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")  # 화면 없는 환경에서도 그림 저장이 되도록
import matplotlib.pyplot as plt
import seaborn as sns

# --- (선택) 차트에 한글을 쓰고 싶다면 아래 두 줄의 주석을 풀 것 ---
# plt.rcParams["font.family"] = "Noto Sans CJK KR"   # 설치된 한글 폰트명으로
# plt.rcParams["axes.unicode_minus"] = False

# ==========================================================
# 0. 설정
# ==========================================================
INPUT_PATH   = "p5r_reviews_preprocessed.csv"   # 분석 대상 데이터
OUTPUT_PATH  = "p5r_train.csv"                   # 추출된 학습 데이터
FIG_DIR      = "figures"
N_PER_CLASS  = 1500   # 클래스별 표본 수 (1500*2 = 3000건, 기준 2000~3000 만족)
MIN_LEN      = 5      # 너무 짧은 리뷰 제거 기준(글자 수)
NONLATIN_MAX = 0.30   # 비라틴 문자 비율이 이 값 이상이면 '번역 실패'로 보고 제외
SEED         = 2026

os.makedirs(FIG_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")


def nonlatin_ratio(s):
    """문자 중 비라틴(한자/가나/키릴 등) 비율을 반환한다.
    전처리에서 영어로 번역되지 않고 원어가 그대로 남은 행을 잡아내기 위함이다.
    Language 필드가 'english'로 잘못 표기된 행까지 글자 기준으로 함께 걸러진다."""
    letters = re.findall(r"[^\s\d\W]", str(s))   # 숫자/기호/공백 제외한 문자류
    if not letters:
        return 0.0
    nonlatin = sum(1 for c in letters if ord(c) > 0x024F)  # 라틴 확장 범위 밖
    return nonlatin / len(letters)


def save_fig(fig, name):
    path = os.path.join(FIG_DIR, name)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    print(f"  - 그림 저장: {path}")


# ==========================================================
# 1. 분석 대상 데이터 로드 및 정리
# ==========================================================
print(f"[1] '{INPUT_PATH}' 로드 중...")
df = pd.read_csv(INPUT_PATH, encoding="utf-8-sig")
df = df.dropna(subset=["Text"])
df["Text"] = df["Text"].astype(str)
df = df[df["Text"].str.len() >= MIN_LEN].reset_index(drop=True)

# 번역이 제대로 되지 않아 원어가 그대로 남은 행 제거 (비라틴 문자 비율 기준)
before = len(df)
df = df[df["Text"].apply(nonlatin_ratio) < NONLATIN_MAX].reset_index(drop=True)
print(f"    번역 누락(비라틴 {int(NONLATIN_MAX*100)}% 이상) 제거: {before - len(df):,}건")

df["text_len"] = df["Text"].str.len()

print(f"    분석 대상 데이터: {len(df):,}건")
print("    라벨 분포:", df["Sentiment"].value_counts().to_dict())

# ==========================================================
# 2. 원본(분석 대상) 데이터 EDA
# ==========================================================
print("\n[2] 원본 데이터 EDA 그림 생성")

# 2-1. 라벨 분포
fig, ax = plt.subplots(figsize=(5, 4))
order = [0, 1]
sns.countplot(x="Sentiment", data=df, order=order, ax=ax)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Negative (0)", "Positive (1)"])
ax.set_title("Sentiment distribution (full data)")
ax.set_xlabel(""); ax.set_ylabel("count")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
save_fig(fig, "eda_label.png")

# 2-2. 언어 분포 top10
fig, ax = plt.subplots(figsize=(6, 4))
top_lang = df["Language"].value_counts().head(10)
sns.barplot(x=top_lang.values, y=top_lang.index, ax=ax)
ax.set_title("Language distribution (top 10)")
ax.set_xlabel("count"); ax.set_ylabel("")
save_fig(fig, "eda_language.png")

# 2-3. 문장 길이 분포 (긴 꼬리 때문에 상위 1% 잘라서 표시)
fig, ax = plt.subplots(figsize=(6, 4))
cap = df["text_len"].quantile(0.99)
sns.histplot(df.loc[df["text_len"] <= cap, "text_len"], bins=50, ax=ax)
ax.set_title("Review length distribution (<= 99th pct)")
ax.set_xlabel("characters"); ax.set_ylabel("count")
save_fig(fig, "eda_length.png")

# ==========================================================
# 3. 학습 데이터 추출 (분포 기반 균형 샘플링)
# ==========================================================
# 부정(0) 비중이 4% 수준으로 매우 작으므로, 단순 랜덤이 아니라
# 소수 클래스(부정)를 최대한 살리고 다수 클래스(긍정)를 같은 수로
# 다운샘플링하여 1:1 균형 학습 데이터를 구성한다.
print("\n[3] 학습 데이터 추출 (라벨 균형 샘플링)")
pos = df[df["Sentiment"] == 1]
neg = df[df["Sentiment"] == 0]

n_neg = min(N_PER_CLASS, len(neg))
n_pos = min(N_PER_CLASS, len(pos))
if n_neg < N_PER_CLASS:
    print(f"    ! 부정 데이터가 {len(neg)}건뿐이라 클래스당 {n_neg}건으로 맞춤")

neg_s = neg.sample(n=n_neg, random_state=SEED)
pos_s = pos.sample(n=n_pos, random_state=SEED)

train = (pd.concat([pos_s, neg_s])
           .sample(frac=1, random_state=SEED)   # 셔플
           .reset_index(drop=True))

print(f"    학습 데이터: {len(train):,}건  분포: {train['Sentiment'].value_counts().to_dict()}")

# ==========================================================
# 4. 학습 데이터 EDA
# ==========================================================
print("\n[4] 학습 데이터 EDA 그림 생성")

fig, ax = plt.subplots(figsize=(5, 4))
sns.countplot(x="Sentiment", data=train, order=order, ax=ax)
ax.set_xticks([0, 1]); ax.set_xticklabels(["Negative (0)", "Positive (1)"])
ax.set_title("Sentiment distribution (training set)")
ax.set_xlabel(""); ax.set_ylabel("count")
for p in ax.patches:
    ax.annotate(f"{int(p.get_height()):,}",
                (p.get_x() + p.get_width() / 2, p.get_height()),
                ha="center", va="bottom", fontsize=9)
save_fig(fig, "train_label.png")

fig, ax = plt.subplots(figsize=(6, 4))
cap = train["text_len"].quantile(0.99)
sns.histplot(data=train[train["text_len"] <= cap],
             x="text_len", hue="Sentiment", bins=40, ax=ax)
ax.set_title("Review length by sentiment (training set)")
ax.set_xlabel("characters"); ax.set_ylabel("count")
save_fig(fig, "train_length.png")

# ==========================================================
# 5. 저장
# ==========================================================
train[["Text", "Sentiment", "Language"]].to_csv(
    OUTPUT_PATH, index=False, encoding="utf-8-sig")
print(f"\n[5] 학습 데이터 저장 완료 -> '{OUTPUT_PATH}'")
print("    EDA 그림은 './figures/' 폴더 참고")