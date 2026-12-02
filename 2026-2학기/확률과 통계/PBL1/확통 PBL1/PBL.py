"""PBL 1단계: 데이터 정제 + 기술통계 (LaDe delivery_jl, 중국 지린시)"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os, sys
from matplotlib import font_manager
# --- 실행 환경 설정: 스크립트가 있는 폴더 기준으로 동작 ---
BASE = os.path.dirname(os.path.abspath(__file__))
os.chdir(BASE)
os.makedirs("out", exist_ok=True); os.makedirs("data", exist_ok=True)
# 한글 폰트: Windows=맑은 고딕, Mac=애플고딕, 그 외=Noto Sans CJK
_fonts = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((f for f in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"] if f in _fonts), None)

plt.rcParams.update({
    "font.family": KFONT or "sans-serif", "axes.unicode_minus": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ecebe8", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 12,
})
BLUE, INK = "#2a78d6", "#0b0b0b"

# ---------- 1. 불러오기 & 운송시간 변수 ----------
# 데이터 파일은 이 코드와 같은 폴더 또는 data 폴더에 두면 됨
src = next((f for f in ["delivery_jl.csv", "data/delivery_jl.csv"] if os.path.exists(f)), None)
if src is None:
    sys.exit(f"delivery_jl.csv 파일을 찾을 수 없어요. 이 폴더에 넣어주세요: {BASE}")
df = pd.read_csv(src)
for c in ["accept_time", "delivery_time"]:          # 원본에 연도가 없어 2022년으로 가정
    df[c] = pd.to_datetime("2022-" + df[c], format="%Y-%m-%d %H:%M:%S")
df["hours"] = (df.delivery_time - df.accept_time).dt.total_seconds() / 3600

# ---------- 2. 정제: 0시간 이하(기록오류), 24시간 초과(이상치) 제거 ----------
n0 = len(df)
c = df[(df.hours > 0) & (df.hours <= 24)].copy()
print(f"원본 {n0:,}건 → 정제 후 {len(c):,}건 (제거 {n0-len(c)}건)")

c["slot"] = pd.cut(c.accept_time.dt.hour, [-1, 7, 8, 11, 24],
                   labels=["8시 이전", "8시대", "9~11시", "12시 이후"])
c["region"] = "구역 " + c.region_id.astype(str)
c.to_csv("data/clean.csv", index=False)

# ---------- 3. 기초 통계량 ----------
h = c.hours
summary = pd.Series({
    "건수": len(h), "평균(시간)": h.mean(), "표준편차": h.std(), "분산": h.var(),
    "중앙값": h.median(), "Q1": h.quantile(.25), "Q3": h.quantile(.75),
    "95백분위": h.quantile(.95), "변동계수(CV)": h.std() / h.mean(),
    "왜도": h.skew(), "첨도": h.kurt(),
}).round(3)
print(summary.to_string())

agg = lambda g: c.groupby(g, observed=True).hours.agg(
    건수="count", 평균="mean", 표준편차="std", 중앙값="median").round(2)
tables = {k: agg(k) for k in ["region", "slot"]}
for k, t in tables.items():
    print("\n[", k, "]\n", t.to_string())

with pd.ExcelWriter("out/step1_통계표.xlsx") as w:
    summary.to_frame("값").to_excel(w, sheet_name="전체요약")
    tables["region"].to_excel(w, sheet_name="구역별")
    tables["slot"].to_excel(w, sheet_name="접수시간대별")

# ---------- 4. 그림 ----------
# (1) 분포 히스토그램
fig, ax = plt.subplots(figsize=(9, 5))
ax.hist(h, bins=np.arange(0, 14.25, 0.25), color=BLUE, edgecolor="#fcfcfb", linewidth=0.6)
top = np.histogram(h, bins=np.arange(0, 14.25, 0.25))[0].max()
ax.set_ylim(0, top * 1.13)
for x, lab in [(h.mean(), f"평균 {h.mean():.2f}h"), (h.median(), f"중앙값 {h.median():.2f}h")]:
    ax.axvline(x, color=INK, lw=1.2, ls="--" if "평균" in lab else ":")
    m = "평균" in lab
    ax.text(x + (0.12 if m else -0.12), top * 1.05, lab, color=INK, ha="left" if m else "right")
ax.set(title="배송 운송시간 분포 (지린시, n=%s)" % f"{len(h):,}",
       xlabel="운송시간 (시간, 접수→배달완료)", ylabel="건수", xlim=(0, 14))
ax.title.set_color(INK)
fig.tight_layout(); fig.savefig("out/fig1_분포.png", dpi=160); plt.close(fig)

# (2)(3) 그룹별 평균 막대
def bar(t, title, fname):
    fig, ax = plt.subplots(figsize=(8, 4.6))
    x = np.arange(len(t))
    ax.bar(x, t["평균"], color=BLUE, width=0.6)
    for i, (m, n) in enumerate(zip(t["평균"], t["건수"])):
        ax.text(i, m + 0.08, f"{m:.2f}h", ha="center", color=INK, fontsize=12)
    ax.set_xticks(x, [f"{i}\n(n={n:,})" for i, n in zip(t.index, t["건수"])])
    ax.set(title=title, ylabel="평균 운송시간 (시간)", ylim=(0, t["평균"].max() * 1.18))
    ax.title.set_color(INK); ax.grid(axis="x", visible=False)
    fig.tight_layout(); fig.savefig(fname, dpi=160); plt.close(fig)

bar(tables["region"], "구역별 평균 운송시간", "out/fig2_구역별.png")
bar(tables["slot"], "접수 시간대별 평균 운송시간", "out/fig3_시간대별.png")