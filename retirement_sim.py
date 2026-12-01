# -*- coding: utf-8 -*-
"""
retirement_sim.py -- 退休提領蒙地卡羅模擬器

參數全部寫死在下方「你的參數」區塊，直接執行即可，不再問問題：

    python retirement_sim.py

設計重點
--------
1. 問題反過來問。主要輸出不是「夠不夠」，
   而是「最早幾歲能退休」，以及不同年支出對應的最早退休年齡前緣。
2. 兩段式支出。理想年支出與底線年支出可能差好幾倍，
   護欄不再用百分比，而是直接在這兩個絕對值之間調整。
3. 加入參數不確定性。連「長期平均報酬率是多少」本身都當成隨機變數，
   而不是假裝你知道。這對一個 60~70 年的提領期是最大的單一誤差來源。

實作重點
---------
* 全程 numpy 向量化：一次推進「所有情境的同一年」，不是逐情境跑迴圈。
* 所有依年齡查表的東西（生命表、支出曲線、年金、大額支出）預先算成陣列，
  主迴圈裡只有算術，沒有函式呼叫也沒有字典查找。
* 金額一律是「萬元」且一律是「今日購買力」的實質金額。
"""

from __future__ import annotations

import math
import sys
import unicodedata
from dataclasses import dataclass, replace

import numpy as np

# ############################################################################
# 一、你的參數（要改就改這裡）
# ############################################################################

AGE_NOW = 30                 # 目前年齡
GENDER = "M"                 # M / F，只影響生命表
CAPITAL = 300.0             # 目前可投資資產（萬，不含自住房）
ANNUAL_SAVE = 40.0           # 退休前每年淨儲蓄（萬，實質）

SPEND_TARGET = 80.0          # 想要的退休年支出（萬，今日購買力）
SPEND_FLOOR = 36.0           # 撐得住的底線年支出（萬）

# ---- 通膨 ----
INFLATION = 2.0              # 平均通膨 %
INFLATION_SD = 1.2           # 通膨波動 %

# ---- 資產配置：80% 股票指數部位 + 20% 現金／備用金 ----
# 股票部位可以是被動指數，也可以是主動策略；主動策略的假設要特別小心，理由寫在下面的註解裡。
W_EQUITY = 0.80              # 股票部位權重
W_CASH = 0.20                # 現金／備用金權重

MKT_RETURN = 8.0             # 台股大盤長期名目含息報酬 %
MKT_SD = 22.0                # 台股年化波動 %（高於全球股市的 17%）
LEVERAGE = 1.0               # 名目部位 / 權益。1.0 = 無槓桿，>1 才是槓桿

# 主動策略的超額報酬（alpha）。預設 0：在沒有長期實盤紀錄前，
# 假設自己有 edge 是這個模型最容易騙自己的地方。
STRATEGY_ALPHA = 0.0         # 策略超額報酬 %
STRATEGY_ALPHA_SD = 2.5      # 你對自己 alpha 的不確定性 %（參數不確定性，不是年度波動）
STRATEGY_COST = 0.3          # 滑價＋手續費＋交易稅的年化拖累 %（周轉率高的策略別低估）

CASH_RETURN = 1.5            # 現金／備用金部位名目報酬 %
CASH_SD = 2.0

# 市場長期報酬本身的不確定性。歷史 8% 不代表未來 8%。
MKT_RETURN_SD = 1.5          # 對「長期平均報酬」這個數字本身的不確定性 %

FAT_TAILS = True             # 年度衝擊用 Student-t(df=5)，崩盤比常態更常發生
T_DF = 5

# ---- 稅與費用 ----
# 交易成本已經算在 STRATEGY_COST 裡，這裡只留股利稅、二代健保等持有期間的稅務拖累。
TAX_DRAG = 0.15              # 年化稅務拖累 %

# ---- 支出微笑曲線 ----
USE_SMILE = True

# ---- 長照 ----
LTC_PROB = 0.40              # 一生需要長照的機率
LTC_COST = 60.0              # 長照期間每年額外支出（萬）
LTC_YEARS = 4.0              # 平均長照年數

# ---- 一次性大額支出：[年齡, 金額(萬), 每隔幾年重複(0=只一次)] ----
LUMPY = [
    [35, 60.0, 15],          # 換車，每 15 年
    [45, 100.0, 0],          # 家庭醫療等一次性缺口
]

# ---- 買房情境（可切換：買或不買）----
BUY_HOUSE_AGE = 38
BUY_HOUSE_COST = 600.0       # 頭期款＋裝潢＋稅費（萬，實質）
BUY_HOUSE_UPKEEP = 8.0       # 買房後每年房屋稅、地價稅、修繕攤提（萬）

# ---- 年金收入：[開始年齡, 每年金額(萬), 是否隨物價調整(1/0)] ----
# 越早退休，勞保／勞退年資越短，金額越低。這裡已經按「早退」保守估過。
PENSIONS = [
    [65, 12.0, 1],           # 勞保年金（年資短，估 12 萬/年）
    [60, 8.0, 0],            # 勞退新制月退（固定金額，不隨物價調整）
]

# ---- 提領護欄：資產縮水時把支出往底線壓 ----
USE_GUARDRAILS = True
GUARD_BAND = 0.20            # 提領率偏離初始值 ±20% 就觸發
GUARD_STEP = 0.10            # 每次調整 10%

# ---- 模擬設定 ----
TRIALS = 20000
SEED = 20260828
SUCCESS_TARGET = 0.90        # 主結果採用的成功率門檻

MAX_AGE = 110

# 整體投組的年化波動。掃描不同年化報酬時，波動固定用這個數字，
# 所以那些線的意思是「報酬變了、風險沒變」——現實中不存在這種好事，
# 報表會一併印出隱含夏普值，讓你自己判斷哪幾條線是幻想。
PORTFOLIO_SD = math.hypot(W_EQUITY * LEVERAGE * MKT_SD, W_CASH * CASH_SD)

# 你目前設定隱含的名目年化複利報酬（算術平均扣掉波動拖累）
BASE_ARITH = W_EQUITY * (LEVERAGE * MKT_RETURN + STRATEGY_ALPHA - STRATEGY_COST) \
             + W_CASH * CASH_RETURN
BASE_CAGR = BASE_ARITH - (PORTFOLIO_SD / 100.0) ** 2 / 2 * 100

RISK_FREE = 1.5              # 名目無風險利率 %，只用來算隱含夏普值


# ############################################################################
# 二、生命表（Gompertz 近似）
# ############################################################################
#   hazard(x) = (1/b)·exp((x-M)/b)，存活 S(x) = exp(-exp((x-M)/b))
#   M 越大越長壽，b 越大死亡年齡越分散。
#   要更精確可換成內政部「簡易生命表」的實際 qx，只需改 _annual_death_prob。

_GOMPERTZ = {"M": (85.0, 9.5), "F": (89.0, 9.0)}


def _annual_death_prob(ages: np.ndarray, gender: str) -> np.ndarray:
    """各年齡當年死亡的條件機率 q(x)。"""
    m, b = _GOMPERTZ.get(gender, _GOMPERTZ["M"])
    h0 = np.exp((ages - m) / b)
    h1 = np.exp((ages + 1 - m) / b)
    return 1.0 - np.exp(-(h1 - h0))


class LifeTable:
    """把生命表預先攤平成一張累積分布表，抽樣時只做一次 searchsorted。"""

    def __init__(self, age_now: int, gender: str):
        self.ages = np.arange(age_now, MAX_AGE + 1)
        q = _annual_death_prob(self.ages.astype(float), gender)
        surv = np.concatenate(([1.0], np.cumprod(1.0 - q)[:-1]))
        pdf = surv * q
        pdf[-1] += 1.0 - pdf.sum()           # 尾巴補齊，確保總和為 1
        self.cdf = np.cumsum(pdf)
        self.surv = surv                     # 活到各年齡（含）的機率

    def sample(self, rng: np.random.Generator, n: int) -> np.ndarray:
        idx = np.searchsorted(self.cdf, rng.random(n))
        return self.ages[np.minimum(idx, len(self.ages) - 1)]

    def expectancy(self) -> float:
        return float((self.ages * np.diff(np.concatenate(([0.0], self.cdf)))).sum())

    def prob_reach(self, age: int) -> float:
        i = age - self.ages[0]
        return float(self.surv[i]) if 0 <= i < len(self.surv) else 0.0


_LIFE_CACHE: dict[int, LifeTable] = {}


def life_table(age: int) -> LifeTable:
    """存活機率是「條件於已經活到這個年齡」，所以每個起算年齡要各自一張表。"""
    lt = _LIFE_CACHE.get(age)
    if lt is None:
        lt = _LIFE_CACHE[age] = LifeTable(age, GENDER)
    return lt


LIFE = life_table(AGE_NOW)


# ############################################################################
# 三、方案：一次模擬要用到的、會被求解器變動的東西
# ############################################################################

@dataclass(frozen=True)
class Plan:
    retire_age: int
    spend: float = SPEND_TARGET
    capital: float = CAPITAL
    buy_house: bool = False
    guardrails: bool = USE_GUARDRAILS
    smile: bool = USE_SMILE
    ltc: bool = True
    lumpy: bool = True
    pensions: bool = True
    inflation: bool = True
    stochastic: bool = True
    param_uncertainty: bool = True
    mortality: bool = True
    plan_to_age: int = 95          # 關掉生命表時的固定終點
    start_age: int = AGE_NOW       # 從幾歲開始算。設成 retire_age 就是「退休當下有這些錢夠不夠」
    cagr: float | None = None      # 指定整體投組的名目年化複利報酬 %。None = 用上面的分層模型


# ---- 依年齡查表：只跟 Plan 的開關有關，一年只算一次 ----------------------

_AGES = np.arange(AGE_NOW, MAX_AGE + 1)


def _lumpy_by_age(plan: Plan) -> np.ndarray:
    """把一次性大額支出攤成 age -> 金額 的陣列。"""
    out = np.zeros(len(_AGES))
    if plan.lumpy:
        for start, amt, every in LUMPY:
            hit = (_AGES == start)
            if every:
                hit |= (_AGES > start) & ((_AGES - start) % every == 0)
            out[hit] += amt
    if plan.buy_house:
        out[_AGES == BUY_HOUSE_AGE] += BUY_HOUSE_COST
        out[_AGES > BUY_HOUSE_AGE] += BUY_HOUSE_UPKEEP
    return out


def _pension_by_age(plan: Plan) -> np.ndarray:
    """年金收入攤成 age -> 實質金額。沒有物價調整的部分逐年打折。"""
    out = np.zeros(len(_AGES))
    if not plan.pensions:
        return out
    infl = INFLATION / 100.0 if plan.inflation else 0.0
    for start, amt, indexed in PENSIONS:
        active = _AGES >= start
        if indexed:
            out[active] += amt
        else:
            years = (_AGES[active] - start).astype(float)
            out[active] += amt / (1.0 + infl) ** years
    return out


def _smile_by_age(plan: Plan) -> np.ndarray:
    """退休微笑曲線：前期高、中期降、後期醫療再升（Blanchett 形狀的二次近似）。"""
    if not plan.smile:
        return np.ones(len(_AGES))
    t = np.maximum(0.0, _AGES - plan.retire_age).astype(float)
    return np.clip(1.0 - 0.014 * t + 0.00075 * t * t, 0.78, 1.12)


# ############################################################################
# 四、模擬引擎
# ############################################################################

@dataclass
class Result:
    success: float
    ruin_ages: np.ndarray
    ends: np.ndarray                # 已排序
    cond_success: dict              # {年齡: (該年齡以上的樣本數, 其中成功數)}
    lived_spend: float              # 實際花到的年支出中位數（護欄調整後）
    floor_rate: float               # 曾經被砍到底線的情境比例
    nest_egg: float                 # 退休當下資產中位數
    ok: np.ndarray                  # 逐情境的成功旗標
    path: list | None = None        # [(年齡, 資產中位數)]，只有 track_path=True 才有

    def pct(self, q: float) -> float:
        return float(np.quantile(self.ends, q)) if len(self.ends) else 0.0


def _draw_shocks(rng: np.random.Generator, n: int) -> np.ndarray:
    """標準化的年度衝擊（變異數 = 1）。"""
    if not FAT_TAILS:
        return rng.standard_normal(n)
    return rng.standard_t(T_DF, n) * math.sqrt((T_DF - 2.0) / T_DF)


def simulate(plan: Plan, trials: int = TRIALS, seed: int = SEED,
             track_path: bool = False,
             capital_override: np.ndarray | None = None) -> Result:
    """
    向量化蒙特卡羅：外層是「年」，內層一次處理全部 trials 個情境。
    回傳成功率、破產年齡分布、身故時剩餘資產分布、分層成功率。
    """
    rng = np.random.default_rng(seed)
    n = trials

    # ---------- 一次性抽樣（每個情境抽一組，整段人生沿用）----------
    if plan.mortality:
        death_age = life_table(plan.start_age).sample(rng, n)
    else:
        death_age = np.full(n, plan.plan_to_age)
    death_age = np.maximum(death_age, plan.retire_age + 1)

    # 長照假設發生在生命末期
    ltc_start = np.full(n, np.inf)
    if plan.ltc:
        hit = rng.random(n) < LTC_PROB
        dur = np.clip(rng.exponential(LTC_YEARS, n), 1.0, 15.0)
        ltc_start[hit] = death_age[hit] - dur[hit]

    # 參數不確定性：連「長期平均報酬」本身都是隨機變數
    if plan.param_uncertainty:
        mkt_mu = MKT_RETURN + MKT_RETURN_SD * rng.standard_normal(n)
        alpha = STRATEGY_ALPHA + STRATEGY_ALPHA_SD * rng.standard_normal(n)
    else:
        mkt_mu = np.full(n, MKT_RETURN)
        alpha = np.full(n, STRATEGY_ALPHA)

    # 指定年化複利報酬（幾何平均）時，換算成模擬要用的算術平均：
    #   算術 ≈ 幾何 + σ²/2   （波動拖累）
    if plan.cagr is not None:
        sd = PORTFOLIO_SD / 100.0
        arith_mu = plan.cagr / 100.0 + sd * sd / 2.0
        if plan.param_uncertainty:
            arith_mu = arith_mu + (MKT_RETURN_SD / 100.0) * rng.standard_normal(n)
    else:
        arith_mu = None

    # ---------- 逐年推進的狀態 ----------
    port = (np.array(capital_override, dtype=float) if capital_override is not None
            else np.full(n, plan.capital))
    ruin_age = np.zeros(n, dtype=np.int16)          # 0 = 沒破產
    guard = np.ones(n)
    base_wr = np.zeros(n)

    # 追蹤「實際過的生活」，否則成功率會把「靠砍支出活下來」偽裝成成功
    spend_sum = np.zeros(n)
    spend_yrs = np.zeros(n)
    hit_floor = np.zeros(n, dtype=bool)
    nest_egg = np.zeros(n)
    path = [] if track_path else None

    lumpy = _lumpy_by_age(plan)
    pension = _pension_by_age(plan)
    smile = _smile_by_age(plan)

    drag = TAX_DRAG / 100.0
    floor_ratio = SPEND_FLOOR / plan.spend if plan.spend > 0 else 1.0

    for i, age in enumerate(_AGES):
        if age < plan.start_age:
            continue
        live = (age < death_age) & (ruin_age == 0)
        if not live.any():
            break

        # ---------- 當年現金流 ----------
        if age < plan.retire_age:
            cash = np.full(n, -ANNUAL_SAVE)          # 負支出 = 儲蓄
        else:
            if age == plan.retire_age:
                nest_egg = port.copy()               # 退休當下的資產

            base = plan.spend * smile[i]
            cash = np.full(n, base)

            if plan.guardrails:
                # 護欄只壓「基本生活支出」，而且下限是 SPEND_FLOOR
                safe_port = np.maximum(port, 1e-9)
                wr = cash / safe_port
                first = live & (base_wr == 0)
                base_wr[first] = wr[first]
                ref = np.maximum(base_wr, 1e-12)
                guard = np.where(wr > ref * (1 + GUARD_BAND), guard * (1 - GUARD_STEP),
                                 np.where(wr < ref * (1 - GUARD_BAND), guard * (1 + GUARD_STEP),
                                          guard))
                guard = np.clip(guard, floor_ratio, 1.15)
                cash = cash * guard

            # 記錄真正過到的生活水準（不含大額、長照，也不扣年金）
            spend_sum += np.where(live, cash, 0.0)
            spend_yrs += live
            if floor_ratio < 1.0:   # 目標等於底線時，「砍到底線」沒有意義
                hit_floor |= live & (guard <= floor_ratio + 1e-9)

            cash = cash + lumpy[i] - pension[i]
            in_ltc = age >= ltc_start
            cash = cash + np.where(in_ltc, LTC_COST, 0.0)

        port = np.where(live, port - cash, port)

        broke = live & (port < 0)
        ruin_age[broke] = age
        live &= ~broke

        # ---------- 當年報酬 ----------
        if plan.stochastic:
            z_mkt = _draw_shocks(rng, n)
            mkt = np.maximum(-0.65, (mkt_mu + MKT_SD * z_mkt) / 100.0)
            cash_r = (CASH_RETURN + CASH_SD * rng.standard_normal(n)) / 100.0
            infl = ((INFLATION + INFLATION_SD * rng.standard_normal(n)) / 100.0
                    if plan.inflation else 0.0)
        else:
            z_mkt = np.zeros(n)
            mkt = np.full(n, MKT_RETURN / 100.0)
            cash_r = np.full(n, CASH_RETURN / 100.0)
            infl = INFLATION / 100.0 if plan.inflation else 0.0

        if plan.cagr is None:
            eq = LEVERAGE * mkt + (alpha - STRATEGY_COST) / 100.0
            nominal = W_EQUITY * np.maximum(eq, -0.95) + W_CASH * cash_r
        else:
            # 指定年化複利報酬時，繞過分層模型，直接用整體投組的報酬分布。
            # cagr 是幾何平均，模擬要的是算術平均，差一個 sd^2/2 的波動拖累。
            nominal = np.maximum(-0.95, arith_mu + (PORTFOLIO_SD / 100.0) * z_mkt)
        real = (1.0 + nominal) / (1.0 + np.maximum(infl, -0.5)) - 1.0 - drag

        port = np.where(live, port * (1.0 + real), port)

        broke = live & (port < 0)
        ruin_age[broke] = age
        port[broke] = 0.0

        if track_path:
            path.append((int(age) + 1, float(np.median(port))))

    ok = ruin_age == 0
    cond = {}
    for mark in (85, 95):
        reached = death_age >= mark
        cond[mark] = (int(reached.sum()), int((reached & ok).sum()))

    lived = spend_sum / np.maximum(spend_yrs, 1.0)
    return Result(
        success=float(ok.mean()),
        ruin_ages=np.sort(ruin_age[~ok]),
        ends=np.sort(np.maximum(port, 0.0)),
        cond_success=cond,
        lived_spend=float(np.median(lived[spend_yrs > 0])) if (spend_yrs > 0).any() else 0.0,
        floor_rate=float(hit_floor.mean()),
        nest_egg=float(np.median(nest_egg)),
        ok=ok,
        path=path,
    )


# ############################################################################
# 五、求解器
# ############################################################################

def earliest_retirement_age(spend: float, target: float = SUCCESS_TARGET,
                            trials: int = 6000, **kw) -> int | None:
    """在給定年支出下，最早可以幾歲退休。成功率對退休年齡單調遞增，用二分搜尋。"""
    lo, hi = AGE_NOW + 1, 75
    if simulate(Plan(hi, spend, **kw), trials, seed=SEED + 1).success < target:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if simulate(Plan(mid, spend, **kw), trials, seed=SEED + 1).success >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def capital_needed_now(spend: float, target: float = SUCCESS_TARGET,
                       trials: int = 6000) -> float | None:
    """如果今天就退休，要有多少錢才能達到 target 成功率。"""
    lo, hi = 0.0, 30000.0
    if simulate(Plan(AGE_NOW, spend, capital=hi), trials, seed=SEED + 2).success < target:
        return None
    for _ in range(18):
        mid = (lo + hi) / 2.0
        if simulate(Plan(AGE_NOW, spend, capital=mid), trials, seed=SEED + 2).success >= target:
            hi = mid
        else:
            lo = mid
    return hi




# 掃描用的起始資本刻度（萬）。上限要足夠高，
# 否則 99% 這種極端門檻在低報酬下會因為超出範圍而被丟掉，曲線就斷了。
CAP_LEVELS = np.geomspace(150.0, 45000.0, 30)


def success_curve(retire_age: int, spend: float, cagr: float | None = None,
                  per_level: int = 3500, seed: int = SEED + 4, **kw) -> np.ndarray:
    """
    一次模擬掃出整條 success(起始資本) 曲線。

    做法是讓每個情境帶不同的起始資本（capital_override），跑完再依刻度分組
    算成功率。這樣「所有信賴水準」共用同一次模擬，比每個水準各做一次
    二分搜尋快 5 倍以上 —— 四張圖之所以跑得動就是靠這個。
    """
    caps = np.repeat(CAP_LEVELS, per_level)
    plan = Plan(retire_age, spend, start_age=retire_age, cagr=cagr, **kw)
    res = simulate(plan, trials=len(caps), seed=seed, capital_override=caps)
    rate = res.ok.reshape(len(CAP_LEVELS), per_level).mean(axis=1)
    return np.maximum.accumulate(rate)      # 成功率本該隨資本遞增，抹掉抽樣雜訊的逆轉


def capital_for(curve: np.ndarray, target: float) -> float | None:
    """從 success 曲線反查達到 target 所需的資本。在對數刻度上內插。"""
    if curve[-1] < target:
        return None
    if curve[0] >= target:
        return float(CAP_LEVELS[0])
    return float(np.exp(np.interp(target, curve, np.log(CAP_LEVELS))))


def earliest_retirement_age(spend: float, target: float = SUCCESS_TARGET,
                            trials: int = 6000, **kw) -> int | None:
    """
    最早可退休年齡，從現在開始整段模擬 —— 累積期的壞運氣也算進去。
    成功率對退休年齡單調遞增，用二分搜尋。
    """
    lo, hi = AGE_NOW + 1, 75
    if simulate(Plan(hi, spend, **kw), trials, seed=SEED + 1).success < target:
        return None
    while lo < hi:
        mid = (lo + hi) // 2
        if simulate(Plan(mid, spend, **kw), trials, seed=SEED + 1).success >= target:
            hi = mid
        else:
            lo = mid + 1
    return lo


def wealth_path(trials: int = 8000, cagr: float | None = None) -> list:
    """不退休、持續儲蓄下的資產中位數路徑，用來跟需求曲線找交點。"""
    never = Plan(MAX_AGE, SPEND_TARGET, mortality=False, plan_to_age=MAX_AGE, cagr=cagr)
    return simulate(never, trials, seed=SEED + 5, track_path=True).path


def crossing_age(path: list, ages: list, need: list) -> float | None:
    """資產中位數路徑與需求曲線的交會年齡（線性內插）。"""
    wealth = dict(path)
    xs = [a for a, v in zip(ages, need) if v]
    ys = [v for v in need if v]
    if len(xs) < 2:
        return None
    prev = None
    for age in range(min(xs), max(xs) + 1):
        w = wealth.get(age)
        if w is None:
            continue
        gap = w - float(np.interp(age, xs, ys))
        if prev is not None and prev[1] < 0 <= gap:
            a0, g0 = prev
            return a0 + (0 - g0) * (age - a0) / (gap - g0)
        prev = (age, gap)
    return None


# ############################################################################
# 六、報表工具
# ############################################################################

def _w(s: str) -> int:
    """字串顯示寬度，中文算 2。"""
    return sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)


def _pad(s: str, width: int) -> str:
    return s + " " * max(0, width - _w(s))


def _money(x: float) -> str:
    return format(x, ",.0f")


def _rule(ch: str = "=", n: int = 72) -> None:
    print(ch * n)


def section(title: str) -> None:
    print()
    _rule()
    print("  " + title)
    _rule()


# ############################################################################
# 七、精簡輸出：四張圖，每個成功率一張
# ############################################################################
#   每張圖：X = 退休年齡，Y = 資產（對數）
#     實線 = 該年化報酬下、退休當天需要的資產
#     虛線 = 該年化報酬下、你的資產中位數成長路徑
#     星號 = 兩者交會，也就是「這個報酬率下可以幾歲退休」

CONFIDENCE = [0.80, 0.90, 0.95, 0.99]

# 名目年化複利報酬（幾何平均）。下限 = 通膨，也就是實質報酬 0、完全被通膨吃掉。
CHART_RETURNS = [INFLATION, 4.0, 6.0, 8.0, 12.0, 20.0]
CHART_AGES = [30, 38, 46, 54, 60, 66]

RETIRE_AGES = [40, 45, 50, 55, 60, 65]      # 文字表 [1] 用的年齡刻度
CHART_PATH = "retirement_chart.png"


def implied_sharpe(cagr: float) -> float:
    """這個年化報酬在固定波動下隱含的夏普值。用來辨認哪幾條線是幻想。"""
    sd = PORTFOLIO_SD / 100.0
    arith = cagr + (sd * sd / 2.0) * 100
    return (arith - RISK_FREE) / PORTFOLIO_SD


def build_everything(spend: float) -> tuple:
    """
    一次算完所有圖表要用的東西。

    回傳 (curves, cap_grid, paths)
      curves[r][conf] = [各 CHART_AGES 的所需資產]
      cap_grid[conf]  = [各 RETIRE_AGES 的所需資產]（你目前的配置）
      paths[r]        = 該報酬率下的資產中位數路徑
    """
    curves = {}
    for r in CHART_RETURNS:
        by_age = [success_curve(a, spend, cagr=r) for a in CHART_AGES]
        curves[r] = {c: [capital_for(sc, c) for sc in by_age] for c in CONFIDENCE}

    base = [success_curve(a, spend) for a in RETIRE_AGES]
    cap_grid = {c: [capital_for(sc, c) for sc in base] for c in CONFIDENCE}

    paths = {r: wealth_path(cagr=r) for r in CHART_RETURNS}
    return curves, cap_grid, paths


def draw_chart(curves: dict, paths: dict, spend: float) -> str | None:
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        import matplotlib.lines as mlines
    except ImportError:
        return None

    plt.rcParams["font.sans-serif"] = ["Microsoft JhengHei", "Microsoft YaHei",
                                       "PingFang TC", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False

    cmap = plt.get_cmap("viridis")
    cols = [cmap(k / max(1, len(CHART_RETURNS) - 1) * 0.88)
            for k in range(len(CHART_RETURNS))]
    lo, hi = CHART_AGES[0] - 1, CHART_AGES[-1] + 1

    fig, axes = plt.subplots(2, 2, figsize=(15, 11.5))

    # 四張圖共用同一組 Y 軸範圍，才看得出成功率拉高把需求整條往上推
    allneed = [v for r in CHART_RETURNS for c in CONFIDENCE
               for v in curves[r][c] if v]
    ylo, yhi = min(allneed) * 0.45, max(allneed) * 2.2

    for ax, conf in zip(axes.ravel(), CONFIDENCE):
        for k, r in enumerate(CHART_RETURNS):
            need, col = curves[r][conf], cols[k]
            wpath = paths[r]

            xs = [a for a, v in zip(CHART_AGES, need) if v]
            ys = [v for v in need if v]
            if xs:
                ax.plot(xs, ys, "-", color=col, lw=2.1)                    # 需求
            ax.plot([a for a, _ in wpath if lo <= a <= hi],
                    [v for a, v in wpath if lo <= a <= hi],
                    "--", color=col, lw=1.6, alpha=0.85)                   # 資產

            cross = crossing_age(wpath, CHART_AGES, need)
            if cross:
                y = float(np.interp(cross, [a for a, _ in wpath],
                                    [v for _, v in wpath]))
                ax.plot([cross], [y], "*", color=col, ms=15, zorder=5,
                        markeredgecolor="white", markeredgewidth=0.9)
                ax.annotate("%.0f 歲" % cross, (cross, y),
                            textcoords="offset points",
                            xytext=(-10, 11 if k % 2 == 0 else -20),
                            color=col, fontsize=9.5, fontweight="bold")

        ax.set_yscale("log")
        ax.set_ylim(ylo, yhi)
        ax.set_yticks([500, 1000, 2000, 3000, 5000, 10000, 20000])
        ax.get_yaxis().set_major_formatter(
            plt.matplotlib.ticker.FuncFormatter(lambda v, _: format(int(v), ",")))
        ax.set_xlim(lo, hi)
        ax.grid(alpha=0.25, ls=":", which="both")
        ax.set_title("成功率 %.0f%%" % (conf * 100), fontsize=13, pad=8)
        ax.set_xlabel("退休年齡", fontsize=10)
        ax.set_ylabel("資產（萬元，今日購買力）", fontsize=10)

    handles = [mlines.Line2D([], [], color=cols[k], lw=2.2,
                             label="年化 %.0f%%" % r)
               for k, r in enumerate(CHART_RETURNS)]
    handles += [mlines.Line2D([], [], color="#555", lw=2.0, label="實線：所需資產"),
                mlines.Line2D([], [], color="#555", lw=1.6, ls="--", label="虛線：你的資產"),
                mlines.Line2D([], [], color="#555", lw=0, marker="*", ms=12,
                              label="星號：可退休年齡")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles) // 2 + 1,
               fontsize=10, frameon=False, bbox_to_anchor=(0.5, -0.005))

    fig.suptitle("每年花 %.0f 萬（今日購買力）：不同年化報酬下，幾歲退休需要多少錢"
                 % spend, fontsize=14.5, y=0.985)
    fig.tight_layout(rect=(0, 0.055, 1, 0.97))
    fig.savefig(CHART_PATH, dpi=140)
    plt.close(fig)
    return CHART_PATH


def report() -> None:
    try:
        sys.stdout.reconfigure(errors="replace")
    except Exception:
        pass

    spend = SPEND_TARGET
    curves, cap_grid, paths = build_everything(spend)

    print()
    print("  每年花 %s 萬（今日購買力），單位：萬元" % _money(spend))

    # ---- [1] 你目前的配置：幾歲退休需要多少 ----
    print()
    print("  [1] 你目前的配置（名目年化 %.1f%%）：退休當下需要的資產" % BASE_CAGR)
    h1 = _pad("退休年齡", 12) + "".join(_pad("%.0f%%" % (c * 100), 11) for c in CONFIDENCE)
    print("  " + h1 + " 屆時預估資產")
    print("  " + "-" * (len(h1) + 14))
    wealth = dict(wealth_path())
    for i, age in enumerate(RETIRE_AGES):
        cells = "".join(_pad(_money(cap_grid[c][i]) if cap_grid[c][i] else "-", 11)
                        for c in CONFIDENCE)
        have = wealth.get(age)
        print("  " + _pad("%d 歲" % age, 12) + cells + (_money(have) if have else "-"))
    print("  " + "-" * (len(h1) + 14))

    # ---- [2] 四張圖上的星號 ----
    print()
    print("  [2] 交會年齡（＝圖上的星號，假設累積期一路走中位數運氣）")
    h2 = _pad("名目年化", 12) + _pad("實質", 10) + \
        "".join(_pad("%.0f%%" % (c * 100), 10) for c in CONFIDENCE)
    print("  " + h2 + " 隱含夏普")
    print("  " + "-" * (len(h2) + 11))
    for r in CHART_RETURNS:
        real = ((1 + r / 100) / (1 + INFLATION / 100) - 1) * 100
        cells = ""
        for c in CONFIDENCE:
            x = crossing_age(paths[r], CHART_AGES, curves[r][c])
            cells += _pad(("%.0f 歲" % x) if x else "追不上", 10)
        mark = "  <- 目前設定附近" if abs(r - BASE_CAGR) < 1.0 else ""
        print("  " + _pad("%.0f%%" % r, 12) + _pad("%+.1f%%" % real, 10) + cells
              + "%.2f" % implied_sharpe(r) + mark)
    print("  " + "-" * (len(h2) + 11))
    print("  波動固定 %.1f%%，所以這幾條線是「報酬變了、風險沒變」。" % PORTFOLIO_SD)
    print("  夏普值 > 1 的長期策略在流動市場幾乎不存在，自己判斷哪幾行是幻想。")

    # ---- [3] 誠實版：累積期也可能倒楣 ----
    print()
    print("  [3] 含累積期風險的最早退休年齡（完整路徑模擬，該用的是這個）")
    h3 = _pad("名目年化", 12) + "".join(_pad("%.0f%%" % (c * 100), 10) for c in CONFIDENCE)
    print("  " + h3)
    print("  " + "-" * len(h3))
    for r in CHART_RETURNS:
        cells = ""
        for c in CONFIDENCE:
            a = earliest_retirement_age(spend, c, cagr=r)
            cells += _pad(("%d 歲" % a) if a else "75+", 10)
        print("  " + _pad("%.0f%%" % r, 12) + cells)
    print("  " + "-" * len(h3))
    print("  [2] 的星號假設累積期運氣中等；[3] 連累積期倒楣也算進去。")
    print("  報酬越低、累積期越長，兩者差距越大（累積期越長，運氣越有時間影響結果）。")

    png = draw_chart(curves, paths, spend)
    print()
    print("  圖：%s" % (png if png else "（未安裝 matplotlib，只有上面的表）"))
    print()


def selftest() -> None:
    """
    關掉所有隨機性後，引擎應該完全等於年金現值公式。
    這是唯一能證明「現金流機制本身沒寫錯」的檢查，改動引擎後請跑一次。
        python retirement_sim.py --selftest
    """
    plan = Plan(AGE_NOW, SPEND_TARGET, capital=0.0, stochastic=False,
                param_uncertainty=False, mortality=False, guardrails=False,
                smile=False, ltc=False, lumpy=False, pensions=False, plan_to_age=95)
    lo, hi = 0.0, 50000.0
    for _ in range(40):
        mid = (lo + hi) / 2.0
        if simulate(replace(plan, capital=mid), trials=1).success:
            hi = mid
        else:
            lo = mid

    nominal = (W_EQUITY * (LEVERAGE * MKT_RETURN + STRATEGY_ALPHA - STRATEGY_COST)
               + W_CASH * CASH_RETURN) / 100.0
    real = (1 + nominal) / (1 + INFLATION / 100.0) - 1 - TAX_DRAG / 100.0
    years = plan.plan_to_age - AGE_NOW
    closed_form = sum(SPEND_TARGET / (1 + real) ** k for k in range(years))
    err = abs(hi - closed_form) / closed_form

    print("引擎解出的所需資本 %.2f 萬" % hi)
    print("年金現值封閉解     %.2f 萬   (實質報酬 %.3f%%，%d 年)" % (closed_form, real * 100, years))
    print("相對誤差 %.4f%%  ->  %s" % (err * 100, "PASS" if err < 1e-4 else "FAIL"))


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        selftest()
    else:
        report()
