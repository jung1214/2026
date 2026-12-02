"""PBL 2~3단계: 확률분포 적합 + 신뢰구간 + 가설검정"""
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
from scipy import stats

plt.rcParams.update({
    "font.family": KFONT or "sans-serif", "axes.unicode_minus": False,
    "figure.facecolor": "#fcfcfb", "axes.facecolor": "#fcfcfb",
    "axes.edgecolor": "#c9c8c3", "axes.labelcolor": "#52514e",
    "xtick.color": "#52514e", "ytick.color": "#52514e",
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#ecebe8", "grid.linewidth": 0.8,
    "axes.axisbelow": True, "font.size": 12,
})
INK, MUTED = "#0b0b0b", "#52514e"
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#9b59d0"]   # 범주색 고정 순서

c = pd.read_csv("data/clean.csv", parse_dates=["accept_time", "delivery_time"])
h = c.hours.values
rng = np.random.default_rng(42)
out = []          # 보고용 텍스트 모음
def log(s=""): print(s); out.append(s)

# =====================================================================
# 1. 확률분포 적합 (최대우도추정)
# =====================================================================
log("■ 1. 확률분포 적합")
cands = {
    "정규분포": stats.norm, "지수분포": stats.expon,
    "로그정규분포": stats.lognorm, "감마분포": stats.gamma, "와이블분포": stats.weibull_min,
}
fits, rows = {}, []
for name, d in cands.items():
    p = d.fit(h) if d is stats.norm else d.fit(h, floc=0)
    fits[name] = (d, p)
    ll = d.logpdf(h, *p).sum()
    k = len(p) - (0 if d is stats.norm else 1)
    D = stats.kstest(h, d.cdf, args=p).statistic
    # 표본 크기가 커서 KS p값은 거의 0이 됨 → 무작위 1,000건 표본으로 KS 검정 반복(100회) 후 p값 중앙값 보고
    ps = [stats.kstest(rng.choice(h, 1000, replace=False), d.cdf, args=p).pvalue for _ in range(100)]
    rows.append({"분포": name, "AIC": 2 * k - 2 * ll, "KS 통계량 D": D,
                 "KS p값(n=1000 표본, 중앙값)": np.median(ps)})
fit_tbl = pd.DataFrame(rows).set_index("분포").sort_values("AIC")
fit_tbl["ΔAIC"] = fit_tbl.AIC - fit_tbl.AIC.min()
log(fit_tbl.round(4).to_string())
best = fit_tbl.index[0]
log(f"→ 가장 잘 맞는 분포: {best}")
bd, bp = fits[best]
log(f"   모수: {np.round(bp, 4)}")
log(f"   예측: P(운송시간 ≤ 4h) = {bd.cdf(4, *bp):.3f} (실제 {np.mean(h<=4):.3f}),"
    f" P(> 8h) = {bd.sf(8, *bp):.3f} (실제 {np.mean(h>8):.3f})")
log(f"   예측 90% 분위수 = {bd.ppf(.9, *bp):.2f}h (실제 {np.quantile(h,.9):.2f}h)")

# 그림 4: 히스토그램 + 적합곡선, Q-Q plot
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
ax = axes[0]
ax.hist(h, bins=np.arange(0, 14.25, 0.25), density=True, color="#d6d5d0", edgecolor="#fcfcfb", label="실제 데이터")
x = np.linspace(0.01, 14, 400)
for col, name in zip(COLORS, ["정규분포", "로그정규분포", "감마분포", "와이블분포"]):
    d, p = fits[name]
    ax.plot(x, d.pdf(x, *p), color=col, lw=2, label=name)
ax.set(title="분포 적합 비교", xlabel="운송시간 (시간)", ylabel="밀도", xlim=(0, 14))
ax.legend(frameon=False)
ax = axes[1]
qs = np.linspace(0.005, 0.995, 199)
emp = np.quantile(h, qs)
for col, name in zip([COLORS[0], COLORS[3]], ["정규분포", "와이블분포"]):
    d, p = fits[name]
    ax.scatter(d.ppf(qs, *p), emp, s=14, color=col, label=name, zorder=3)
ax.plot([0, 14], [0, 14], color=MUTED, lw=1, ls="--")
ax.set(title="Q-Q plot (점이 대각선에 붙을수록 잘 맞음)", xlabel="이론 분위수 (시간)",
       ylabel="실제 분위수 (시간)", xlim=(-2, 14), ylim=(0, 14))
ax.legend(frameon=False)
for a in axes: a.title.set_color(INK)
fig.tight_layout(); fig.savefig("out/fig4_분포적합.png", dpi=160); plt.close(fig)

# =====================================================================
# 2. 신뢰구간
# =====================================================================
log("\n■ 2. 평균 운송시간의 95% 신뢰구간")
def ci(v, conf=.95):
    m, se = v.mean(), stats.sem(v)
    lo, hi = stats.t.interval(conf, len(v) - 1, loc=m, scale=se)
    return m, lo, hi
m, lo, hi = ci(h)
boot = [rng.choice(h, len(h)).mean() for _ in range(2000)]
log(f"전체: 평균 {m:.3f}h, t-신뢰구간 [{lo:.3f}, {hi:.3f}], 부트스트랩 [{np.quantile(boot,.025):.3f}, {np.quantile(boot,.975):.3f}]")
ci_rows = []
for r, g in c.groupby("region"):
    m, lo, hi = ci(g.hours.values); ci_rows.append((r, len(g), m, lo, hi))
ci_tbl = pd.DataFrame(ci_rows, columns=["구역", "건수", "평균", "하한", "상한"]).set_index("구역").sort_values("평균")
log(ci_tbl.round(3).to_string())

# 그림 5: 구역별 평균 + 95% CI
fig, ax = plt.subplots(figsize=(8, 4.2))
y = np.arange(len(ci_tbl))
ax.errorbar(ci_tbl.평균, y, xerr=[ci_tbl.평균 - ci_tbl.하한, ci_tbl.상한 - ci_tbl.평균],
            fmt="o", color=COLORS[0], ms=8, capsize=5, lw=2)
for i, (mm, hh) in enumerate(zip(ci_tbl.평균, ci_tbl.상한)):
    ax.text(hh + 0.04, i, f"{mm:.2f}h", va="center", color=INK)
ax.axvline(h.mean(), color=MUTED, ls="--", lw=1)
ax.text(h.mean(), len(ci_tbl) - 0.45, f" 전체 평균 {h.mean():.2f}h", color=MUTED, fontsize=11)
ax.set_yticks(y, ci_tbl.index)
ax.set(title="구역별 평균 운송시간과 95% 신뢰구간", xlabel="평균 운송시간 (시간)", ylim=(-0.6, len(ci_tbl) - 0.2))
ax.title.set_color(INK); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig("out/fig5_구역별_신뢰구간.png", dpi=160); plt.close(fig)

# =====================================================================
# 3. 가설검정 (유의수준 α = 0.05)
# =====================================================================
log("\n■ 3. 가설검정 (α = 0.05)")
def eta2(df, col):
    grand = df.hours.mean()
    ssb = df.groupby(col).hours.apply(lambda v: len(v) * (v.mean() - grand) ** 2).sum()
    return ssb / ((df.hours - grand) ** 2).sum()
def cohen_d(a, b):
    sp = np.sqrt(((len(a)-1)*a.var(ddof=1) + (len(b)-1)*b.var(ddof=1)) / (len(a)+len(b)-2))
    return (a.mean() - b.mean()) / sp

# (H1) 구역 간 평균 차이
groups = [g.hours.values for _, g in c.groupby("region")]
F, pF = stats.f_oneway(*groups)
H, pK = stats.kruskal(*groups)
log(f"[가설1] H0: 4개 구역의 평균 운송시간은 같다")
log(f"  일원분산분석 F = {F:.1f}, p = {pF:.2e} / 크루스칼-왈리스 H = {H:.1f}, p = {pK:.2e} / 효과크기 η² = {eta2(c,'region'):.3f}")
names = sorted(c.region.unique())
tk = stats.tukey_hsd(*[c.loc[c.region == n, "hours"].values for n in names])
log("  Tukey 사후검정 (p값):")
for i in range(len(names)):
    for j in range(i + 1, len(names)):
        log(f"    {names[i]} vs {names[j]}: 차이 {tk.statistic[i,j]:+.2f}h, p = {tk.pvalue[i,j]:.4f}")

# (H2) 구역 165 vs 나머지 (Welch t-검정, 단측: 165가 더 느리다)
a = c.loc[c.region_id == 165, "hours"]; b = c.loc[c.region_id != 165, "hours"]
t, pt = stats.ttest_ind(a, b, equal_var=False, alternative="greater")
log(f"[가설2] H0: 구역 165의 평균 ≤ 나머지 구역 평균 (H1: 165가 더 느리다)")
log(f"  Welch t = {t:.2f}, p = {pt:.2e}, 평균차 {a.mean()-b.mean():.2f}h, Cohen's d = {cohen_d(a,b):.2f}")

# (H3) 오전 접수 vs 오후 접수
am = c.loc[c.accept_time.dt.hour < 12, "hours"]; pm = c.loc[c.accept_time.dt.hour >= 12, "hours"]
t, pt = stats.ttest_ind(am, pm, equal_var=False)
log(f"[가설3] H0: 오전(12시 전) 접수와 오후 접수의 평균 운송시간은 같다")
log(f"  Welch t = {t:.2f}, p = {pt:.2e}, 평균차 {am.mean()-pm.mean():.2f}h, Cohen's d = {cohen_d(am,pm):.2f}")

# (H4) 배송기사 간 차이 (100건 이상 기사만)
cnt = c.courier_id.value_counts(); big = c[c.courier_id.isin(cnt[cnt >= 100].index)]
F, pF = stats.f_oneway(*[g.hours.values for _, g in big.groupby("courier_id")])
log(f"[가설4] H0: 배송기사(100건 이상, {big.courier_id.nunique()}명) 간 평균 운송시간은 같다")
log(f"  F = {F:.1f}, p = {pF:.2e}, η² = {eta2(big,'courier_id'):.3f}")

# (H5) 요일 차이
F, pF = stats.f_oneway(*[g.hours.values for _, g in c.groupby(c.accept_time.dt.dayofweek)])
log(f"[가설5] H0: 요일별 평균 운송시간은 같다 → F = {F:.2f}, p = {pF:.3f}, η² = {eta2(c.assign(wd=c.accept_time.dt.dayofweek),'wd'):.4f}")

# 요인별 설명력 비교
log("\n■ 4. 요인별 설명력 (η² = 운송시간 변동 중 그 요인이 설명하는 비율)")
c2 = c.assign(hour=c.accept_time.dt.hour, wd=c.accept_time.dt.dayofweek, month=c.accept_time.dt.month)
imp = pd.Series({"배송기사": eta2(c2, "courier_id"), "접수 시각": eta2(c2, "hour"),
                 "구역": eta2(c2, "region"), "월": eta2(c2, "month"), "요일": eta2(c2, "wd")}).sort_values()
log((imp * 100).round(2).astype(str).add("%").to_string())

fig, ax = plt.subplots(figsize=(8, 4))
ax.barh(imp.index, imp.values * 100, color=COLORS[0], height=0.55)
for i, v in enumerate(imp.values * 100):
    ax.text(v + 0.3, i, f"{v:.1f}%", va="center", color=INK)
ax.set(title="운송시간 변동에 대한 요인별 설명력 (η²)", xlabel="설명 비율 (%)", xlim=(0, imp.max() * 118))
ax.title.set_color(INK); ax.grid(axis="y", visible=False)
fig.tight_layout(); fig.savefig("out/fig6_요인별_설명력.png", dpi=160); plt.close(fig)

with pd.ExcelWriter("out/step2_검정결과.xlsx") as w:
    fit_tbl.round(4).to_excel(w, sheet_name="분포적합")
    ci_tbl.round(3).to_excel(w, sheet_name="구역별_신뢰구간")
    (imp * 100).round(2).to_frame("η²(%)").to_excel(w, sheet_name="요인별_설명력")
open("out/step2_결과요약.txt", "w", encoding="utf-8").write("\n".join(out))