"""PBL 교재 1~5단원 개념으로 다시 설명하는 분석
- 분포 선택: 왜도(3.2) + 확률밀도함수/누적분포함수(5.2)
- 그룹 비교: 조건부 확률(4.3), 표준점수(3.3), 분산 비율(3.2)
- 개선안 효과: 기댓값(5.3), 전확률 공식(4단원)
※ 신뢰구간·t-검정(교재 10~11단원)은 step2 결과를 그대로 사용
"""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import os
from matplotlib import font_manager
from scipy import stats

BASE = os.path.dirname(os.path.abspath(__file__)); os.chdir(BASE)
os.makedirs("out", exist_ok=True)
_fonts = {f.name for f in font_manager.fontManager.ttflist}
KFONT = next((f for f in ["Malgun Gothic", "AppleGothic", "Noto Sans CJK KR", "NanumGothic"] if f in _fonts), None)
plt.rcParams.update({
    "font.family": KFONT or "sans-serif", "axes.unicode_minus": False,
    "figure.facecolor": "#fafafa", "axes.facecolor": "#fafafa",
    "axes.edgecolor": "#d0d5db", "axes.labelcolor": "#4b5563",
    "xtick.color": "#4b5563", "ytick.color": "#4b5563",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ececec", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 12,
})
INK, MUTED, BLUE, RED, GRAY = "#0b0b0b", "#4b5563", "#2563eb", "#e5484d", "#c3c8ce"
out = []
def log(s=""): print(s); out.append(s)

c = pd.read_csv("data/clean.csv", parse_dates=["accept_time", "delivery_time"])
h = c.hours.values
SLOW = [2709, 3156]

# =====================================================================
# 1. 분포 선택: 왜도(3.2) → 오른쪽 꼬리 / 확률밀도함수 비교(5.2)
# =====================================================================
log("■ 1. 분포 선택 (교재 3.2 왜도, 5.2 연속확률변수)")
sk = pd.Series(h).skew()
log(f"표본 왜도 = {sk:.2f} > 0 → 오른쪽 꼬리가 긴 양의 비대칭 → 왜도 0인 정규분포는 부적합")
nm = stats.norm(*stats.norm.fit(h))
wb_p = stats.weibull_min.fit(h, floc=0); wb = stats.weibull_min(*wb_p)
log(f"와이블 확률밀도함수 f(x) = (k/λ)(x/λ)^(k-1)·exp(-(x/λ)^k),  k = {wb_p[0]:.2f}, λ = {wb_p[2]:.2f}")
rows = []
for name, lo, hi in [("4시간 이내", 0, 4), ("4~8시간", 4, 8), ("8시간 초과", 8, np.inf)]:
    real = np.mean((h > lo) & (h <= hi))
    pw = wb.cdf(hi) - wb.cdf(lo); pn = nm.cdf(hi) - nm.cdf(lo)
    rows.append((name, real, pw, pn))
tbl = pd.DataFrame(rows, columns=["구간", "실제 비율", "와이블 F(b)-F(a)", "정규 F(b)-F(a)"]).set_index("구간")
log((tbl * 100).round(1).to_string())
log(f"정규분포는 P(X<0) = {nm.cdf(0):.1%} → 운송시간이 음수일 확률이 생겨 모순")

fig, ax = plt.subplots(figsize=(10, 4.6))
ax.hist(h, bins=np.arange(0, 14.25, 0.25), density=True, color="#dfe3e8", edgecolor="#fafafa", label="실제 데이터 (상대도수)")
x = np.linspace(-2, 14, 500)
ax.plot(x, nm.pdf(x), color=MUTED, lw=2, ls="--", label="정규분포")
ax.plot(x, wb.pdf(x), color=BLUE, lw=2.5, label="와이블분포")
ax.axvline(0, color="#d0d5db", lw=1)
ax.text(8.3, wb.pdf(3) * 0.95, f"왜도 = {sk:.2f} > 0\n→ 오른쪽으로 긴 꼬리", color=INK, fontsize=13)
ax.set(title="실제 분포와 확률밀도함수 f(x) 비교", xlabel="운송시간 (시간)", ylabel="밀도", xlim=(-2, 14))
ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.72)); ax.title.set_color(INK)
fig.tight_layout(); fig.savefig("out/fig4b_분포선택.png", dpi=160); plt.close(fig)

# =====================================================================
# 2. 그룹 비교: 조건부 확률(4.3) + 표준점수(3.3)
# =====================================================================
log("\n■ 2. 그룹 비교 (교재 4.3 조건부 확률, 3.3 표준점수)")
sd = h.std(ddof=1)
log("P(8시간 초과 | 구역): " + ", ".join(f"구역 {k} {np.mean(v>8):.1%}" for k, v in c.groupby("region_id").hours))
r165 = c.region_id == 165
log(f"구역 165 vs 나머지: 평균 차 {c.hours[r165].mean()-c.hours[~r165].mean():.2f}h = 표준편차의 {(c.hours[r165].mean()-c.hours[~r165].mean())/sd:.2f}배")
am = c.hours[c.accept_time.dt.hour < 12]; pm = c.hours[c.accept_time.dt.hour >= 12]
log(f"오전 vs 오후 접수: 평균 차 {am.mean()-pm.mean():.2f}h = 표준편차의 {(am.mean()-pm.mean())/sd:.2f}배, P(8h 초과) {np.mean(am>8):.1%} vs {np.mean(pm>8):.1%}")
wd = c.groupby(c.accept_time.dt.dayofweek).hours.mean()
log(f"요일별 평균 최대 차 {wd.max()-wd.min():.2f}h = 표준편차의 {(wd.max()-wd.min())/sd:.2f}배 → 차이 거의 없음")

# =====================================================================
# 3. 요인별 설명력 = 그룹 평균의 분산 ÷ 전체 분산 (3.2)
# =====================================================================
log("\n■ 3. 요인별 설명력 = (그룹 평균들의 분산) ÷ (전체 분산)  (교재 3.2 분산)")
def ratio(col):
    g = c.groupby(col).hours.transform("mean")
    return np.var(g) / np.var(c.hours)
c2 = c.assign(hour=c.accept_time.dt.hour, wd=c.accept_time.dt.dayofweek, month=c.accept_time.dt.month)
c = c2
imp = pd.Series({"배송기사": ratio("courier_id"), "접수 시각": ratio("hour"), "구역": ratio("region_id"),
                 "월": ratio("month"), "요일": ratio("wd")}).sort_values()
log((imp * 100).round(1).astype(str).add("%").to_string())
fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(imp.index, imp.values * 100, color=BLUE, height=0.55)
for i, v in enumerate(imp.values * 100):
    ax.text(v + 0.3, i, f"{v:.1f}%", va="center", color=INK)
ax.set(title="요인별 설명력 = 그룹 평균의 분산 ÷ 전체 분산", xlabel="설명 비율 (%)", xlim=(0, imp.max() * 118))
ax.title.set_color(INK); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig("out/fig6b_요인별_설명력.png", dpi=160); plt.close(fig)

# =====================================================================
# 4. 지연 기사 진단: 같은 배송지(AOI) 비교 + 조건부 확률
# =====================================================================
log("\n■ 4. 구역 165 지연 기사 진단")
R = c[r165].assign(slow=lambda d: d.courier_id.isin(SLOW))
pa = R.groupby(["aoi_id", "slow"]).hours.mean().unstack().dropna()
both = R[R.aoi_id.isin(pa.index)]
log(f"두 그룹이 모두 배송한 배송지 {len(pa)}곳, 지연 기사가 더 느린 곳 {np.mean(pa[True] > pa[False]):.0%}, 평균 차 {(pa[True]-pa[False]).mean():.2f}h")
log(f"P(8h 초과 | 지연 기사) = {np.mean(both[both.slow].hours>8):.1%}, P(8h 초과 | 다른 기사) = {np.mean(both[~both.slow].hours>8):.1%}")

# =====================================================================
# 5. 개선안 A: 기댓값(5.3) + 전확률 공식(4단원)
#    지연 기사의 배송 1건 → 같은 배송지 다른 기사의 운송시간 분포를 따른다고 가정
# =====================================================================
log("\n■ 5. 개선안 A 효과 (교재 5.3 기댓값, 4단원 전확률 공식)")
O = R[~R.slow]; S = R[R.slow]
om = O.groupby("aoi_id").hours.agg(["mean", "count"]); use = om[om["count"] >= 3].index
alls = O.hours
def cond_mean(a): return om.loc[a, "mean"] if a in use else alls.mean()
def cond_tail(a, t):
    v = O.hours[O.aoi_id == a] if a in use else alls
    return np.mean(v > t)
E_after = (O.hours.sum() + S.aoi_id.map(cond_mean).sum()) / len(R)
log(f"E[구역 165 운송시간]: {R.hours.mean():.2f}h → {E_after:.2f}h ({1-E_after/R.hours.mean():.0%} 감소)")
city_after = (c.hours.sum() - S.hours.sum() + S.aoi_id.map(cond_mean).sum()) / len(c)
log(f"E[전체 운송시간]: {c.hours.mean():.3f}h → {city_after:.3f}h")
ts = np.linspace(0, 12, 121)
before = np.array([np.mean(R.hours > t) for t in ts])
aoi_cnt = S.aoi_id.value_counts()
after = np.array([(np.sum(O.hours > t) + sum(n * cond_tail(a, t) for a, n in aoi_cnt.items())) / len(R) for t in ts])
for t in [4, 6, 8]:
    i = int(round(t * 10))
    log(f"  P(T > {t}h): {before[i]:.1%} → {after[i]:.1%}")

reg = c.groupby("region_id").hours.mean().to_frame("before"); reg["after"] = reg.before; reg.loc[165, "after"] = E_after
fig, ax = plt.subplots(figsize=(8.5, 4.8))
xx = np.arange(len(reg)); wd_ = 0.36
ax.bar(xx - wd_/2 - 0.01, reg.before, wd_, color=GRAY, label="현재")
ax.bar(xx + wd_/2 + 0.01, reg.after, wd_, color=BLUE, label="개선안 A 적용 (기댓값)")
for i, (b, a) in enumerate(zip(reg.before, reg.after)):
    ax.text(i - wd_/2, b + 0.06, f"{b:.2f}", ha="center", color=MUTED, fontsize=11)
    ax.text(i + wd_/2, a + 0.06, f"{a:.2f}", ha="center", color=INK, fontsize=11)
ax.set_xticks(xx, [f"구역 {i}" for i in reg.index])
ax.set(title="개선안 A(지연 기사 물량 재배정) 적용 시 구역별 평균 운송시간", ylabel="평균 운송시간 (시간)", ylim=(0, reg.before.max() * 1.18))
ax.legend(frameon=False, loc="upper left"); ax.title.set_color(INK); ax.grid(axis="x", visible=False)
fig.tight_layout(); fig.savefig("out/fig7b_개선안A_기댓값.png", dpi=160); plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.6))
ax.plot(ts, before * 100, color=GRAY, lw=2.5, label="현재")
ax.plot(ts, after * 100, color=BLUE, lw=2.5, label="개선안 A 적용")
for t in [6, 8]:
    i = int(round(t * 10)); b_, a_ = before[i] * 100, after[i] * 100
    ax.plot([t, t], [a_, b_], color=MUTED, lw=1, ls=":")
    ax.text(t + 0.15, b_ + 1.5, f"{b_:.1f}%", color=MUTED); ax.text(t - 0.15, a_ - 1.5, f"{a_:.1f}%", color=INK, ha="right", va="top")
ax.set(title="구역 165: 운송시간이 t시간을 넘을 확률 (전확률 공식)", xlabel="t (시간)", ylabel="P(운송시간 > t) (%)", xlim=(0, 12), ylim=(0, 102))
ax.legend(frameon=False); ax.title.set_color(INK)
fig.tight_layout(); fig.savefig("out/fig9b_지연확률_전확률.png", dpi=160); plt.close(fig)

# =====================================================================
# 6. 개선안 B: 물량과 운송시간 (상관계수 3.4)
# =====================================================================
log("\n■ 6. 개선안 B (교재 3.4 상관계수)")
cd = c.assign(date=c.accept_time.dt.date).groupby(["courier_id", "date"]).agg(n=("hours", "size"), m=("hours", "mean")).reset_index()
cd = cd[cd.n >= 5]; cd = cd[cd.groupby("courier_id").date.transform("size") >= 10]
cd["rel"] = cd.n / cd.groupby("courier_id").n.transform("mean")
cd["dev"] = cd.m - cd.groupby("courier_id").m.transform("mean")
per = cd.groupby(["courier_id", cd.rel > 1.25]).dev.mean().unstack().dropna()
log(f"평소 대비 물량과 평소 대비 운송시간의 상관계수 r = {np.corrcoef(cd.rel, cd.dev)[0,1]:.2f}")
log(f"기사 {len(per)}명 중 {int((per[True] > per[False]).sum())}명이 과부하일(평소의 125% 초과)에 더 느림")

open("out/step5_결과요약.txt", "w", encoding="utf-8").write("\n".join(out))