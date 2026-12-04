"""每日 18:10 台股收盤快報：加權指數、漲跌、成交金額、均線、櫃買、三大法人、KD、MACD9、RSI，
依 KD 綜合法判斷多空並以 MACD 確認，推播到 Telegram。

用法：
  uv run python market_report.py            # 計算並推播
  uv run python market_report.py --dry      # 只印出，不推播
  uv run python market_report.py --wait     # 今日資料還沒更新時，每 5 分鐘重試，最多 30 分鐘（雲端排程用）
"""
import os, sys, time
from datetime import datetime, timedelta, timezone
import requests
import pandas as pd
from dotenv import load_dotenv

load_dotenv()
URL = "https://api.finmindtrade.com/api/v4/data"
TW = timezone(timedelta(hours=8))
WEEK = "一二三四五六日"


def finmind(dataset, data_id=None, start=None):
    p = {"dataset": dataset, "start_date": start, "token": os.environ["FINMIND_TOKEN"]}
    if data_id:
        p["data_id"] = data_id
    r = requests.get(URL, params=p, timeout=30)
    j = r.json()
    if r.status_code != 200:
        raise RuntimeError(f"{dataset}/{data_id}: {j.get('msg')}")
    return pd.DataFrame(j.get("data", []))


def price_df(data_id, days=260):
    start = (datetime.now(TW) - timedelta(days=days)).strftime("%Y-%m-%d")
    df = finmind("TaiwanStockPrice", data_id, start)
    if df.empty:
        return df
    df = df.rename(columns={"max": "high", "min": "low"})
    df["date"] = pd.to_datetime(df["date"])
    for c in ("open", "high", "low", "close", "Trading_money"):
        if c in df:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.sort_values("date").drop_duplicates("date").reset_index(drop=True)


def indicators(df):
    df = df.copy()
    # KD（9 日，台灣常用算法：K = 2/3 前K + 1/3 RSV，起始 50）
    lo, hi = df["low"].rolling(9).min(), df["high"].rolling(9).max()
    rsv = ((df["close"] - lo) / (hi - lo) * 100).fillna(50)
    k, d, ks, ds = 50.0, 50.0, [], []
    for v in rsv:
        k = k * 2 / 3 + v / 3
        d = d * 2 / 3 + k / 3
        ks.append(k); ds.append(d)
    df["k"], df["d"] = ks, ds
    # MACD（12, 26, 9）
    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["dif"] = ema12 - ema26
    df["macd9"] = df["dif"].ewm(span=9, adjust=False).mean()
    df["osc"] = df["dif"] - df["macd9"]
    # RSI（14，Wilder）
    diff = df["close"].diff()
    up = diff.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    dn = (-diff.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + up / dn)
    for n in (5, 20, 60):
        df[f"ma{n}"] = df["close"].rolling(n).mean()
    return df


def judge(df):
    t, y = df.iloc[-1], df.iloc[-2]
    k, d, kp, dp = t.k, t.d, y.k, y.d
    golden = k > d and kp <= dp
    death = k < d and kp >= dp
    # K > D 連續天數
    days = 0
    for i in range(len(df) - 1, -1, -1):
        if df.k.iloc[i] > df.d.iloc[i]: days += 1
        else: break
    last3 = df.k.iloc[-3:]
    if golden and min(k, kp) < 30:
        lvl, label, adv, bias = 2, "🟢🟢 強烈偏多", "低檔黃金交叉，可分批布局", 1
    elif death and max(k, kp) > 70:
        lvl, label, adv, bias = -2, "🔴🔴 強烈偏空", "高檔死亡交叉，獲利了結、降低持股", -1
    elif (last3 > 80).all():
        lvl, label, adv, bias = 1, "🟢 強勢（高檔鈍化）", "K 值連 3 日 > 80，續抱但勿追高", 1
    elif (last3 < 20).all():
        lvl, label, adv, bias = -1, "🔴 弱勢（低檔鈍化）", "K 值連 3 日 < 20，勿殺低，等待黃金交叉", -1
    elif abs(k - d) < 2:
        lvl, label, adv, bias = 0, "⚪ 中性", "K、D 糾結，方向未明，觀望", 0
    elif golden or (k > d and 50 <= k <= 80):
        lvl, label, adv, bias = 1, "🟢 偏多", "持股續抱，拉回可加碼", 1
    elif death or (k < d and 20 <= k < 50):
        lvl, label, adv, bias = -1, "🔴 偏空", "減碼、保守操作", -1
    elif k > d:
        lvl, label, adv, bias = 1, "🟢 偏多（低檔回升）", "KD 低檔翹頭，可留意布局時機", 1
    else:
        lvl, label, adv, bias = -1, "🔴 偏空（高檔轉弱）", "KD 高檔轉弱，留意回檔風險", -1
    kd_note = (f"KD 今日黃金交叉" if golden else f"KD 今日死亡交叉" if death
               else f"K>D 第 {days} 天" if k > d else "K<D")
    # MACD 確認
    osc, oscp = t.osc, y.osc
    if bias > 0:
        if osc > 0 and osc >= oscp: m = "MACD 柱狀體為正且擴大 ✅ 確認"
        elif osc > 0: m = "MACD 多方但動能減弱 ⚠️"
        elif osc > oscp: m = "MACD 柱狀體負值收斂，尚未翻正 ⚠️"
        else: m = "MACD 仍偏空 ❌ 訊號分歧"
    elif bias < 0:
        if osc < 0 and osc <= oscp: m = "MACD 柱狀體為負且擴大 ✅ 確認"
        elif osc < 0: m = "MACD 空方但跌勢減緩 ⚠️"
        elif osc < oscp: m = "MACD 柱狀體正值收斂，尚未翻負 ⚠️"
        else: m = "MACD 仍偏多 ❌ 訊號分歧"
    else:
        m = f"MACD 柱狀體 {'正' if osc > 0 else '負'}值、{'擴大' if abs(osc) >= abs(oscp) else '收斂'}"
    return label, adv, kd_note, m


def institutional(day):
    try:
        df = finmind("TaiwanStockTotalInstitutionalInvestors", start=day)
        df = df[df["date"] == day]
        if df.empty:
            return None
        net = {r["name"]: (float(r["buy"]) - float(r["sell"])) / 1e8 for _, r in df.iterrows()}
        g = lambda *ks: sum(net.get(k, 0) for k in ks)
        foreign = g("Foreign_Investor", "Foreign_Dealer_Self")
        trust = g("Investment_Trust")
        dealer = g("Dealer_self", "Dealer_Hedging")
        total = net.get("total", foreign + trust + dealer)
        return foreign, trust, dealer, total
    except Exception as e:
        print("[法人] 取得失敗:", e)
        return None


def fmt(v, digits=2):
    return f"{v:+,.{digits}f}"


def build(wait=False):
    today = datetime.now(TW).strftime("%Y-%m-%d")
    for attempt in range(7 if wait else 1):
        tx = price_df("TAIEX")
        if not tx.empty and tx["date"].iloc[-1].strftime("%Y-%m-%d") == today:
            break
        if wait and attempt < 6:
            print(f"今日加權資料尚未更新，5 分鐘後重試（{attempt + 1}/6）")
            time.sleep(300)
    if tx.empty:
        raise SystemExit("取不到加權指數資料")
    data_day = tx["date"].iloc[-1].strftime("%Y-%m-%d")
    if wait and data_day != today:
        print(f"今日（{today}）無加權收盤資料，可能休市，不推播")
        return None

    tx = indicators(tx)
    t, y = tx.iloc[-1], tx.iloc[-2]
    chg = t.close - y.close
    pct = chg / y.close * 100
    arrow = "▲" if chg > 0 else "▼" if chg < 0 else "－"
    dt = tx["date"].iloc[-1]
    L = [f"📊 *台股收盤快報* {dt:%Y/%m/%d}（{WEEK[dt.weekday()]}）", ""]
    L.append(f"加權指數 *{t.close:,.2f}*")
    L.append(f"{arrow} {fmt(chg)}（{pct:+.2f}%）")
    # 5. 成交金額
    if "Trading_money" in tx and pd.notna(t.Trading_money) and t.Trading_money > 0:
        amt, amtp = t.Trading_money / 1e8, y.Trading_money / 1e8
        L.append(f"成交金額 {amt:,.0f} 億（較前日 {(amt / amtp - 1) * 100:+.1f}%）" if amtp else f"成交金額 {amt:,.0f} 億")
    # 6. 均線位置
    pos = [f"{n}日{'▲' if t.close > t[f'ma{n}'] else '▼'}" for n in (5, 20, 60)]
    above = [n for n, lbl in zip(("5日", "月", "季"), (5, 20, 60)) if t.close > t[f"ma{lbl}"]]
    L.append("均線：" + " ".join(pos) + ("（站上" + "、".join(above) + "線）" if above else "（全數跌破）"))
    # 7. 櫃買指數
    try:
        tp = price_df("TPEx", days=20)
        if not tp.empty and tp["date"].iloc[-1] == dt and len(tp) >= 2:
            c2 = tp.close.iloc[-1] - tp.close.iloc[-2]
            L.append(f"櫃買指數 {tp.close.iloc[-1]:,.2f}（{fmt(c2)}，{c2 / tp.close.iloc[-2] * 100:+.2f}%）")
        else:
            L.append("櫃買指數：資料尚未更新")
    except Exception as e:
        print("[櫃買] 取得失敗:", e)
        L.append("櫃買指數：無法取得")
    # 8. 三大法人
    inst = institutional(data_day)
    L.append("")
    if inst:
        f_, tr, de, tot = inst
        L.append(f"🏦 *三大法人*（億元）合計 {fmt(tot)}")
        L.append(f"外資 {fmt(f_)}｜投信 {fmt(tr)}｜自營 {fmt(de)}")
    else:
        L.append("🏦 三大法人：今日資料尚未公布")
    # 技術指標（燈號 + 數值 + 一行說明）
    def arr(v, dg=1):
        return f"↑{abs(v):,.{dg}f}" if v > 0 else f"↓{abs(v):,.{dg}f}" if v < 0 else "→0"

    def streak(cond):
        n = 0
        for v in reversed(cond.tolist()):
            if v: n += 1
            else: break
        return n

    up = tx.k > tx.d
    if abs(t.k - t.d) < 2:
        kd_light = "⚪"
    else:
        kd_light = "🟢" if t.k > t.d else "🔴"
    if t.k > t.d:
        n = streak(up); kd_txt = "今日金叉" if n == 1 else f"金叉第 {n} 天"
    else:
        n = streak(~up); kd_txt = "今日死叉" if n == 1 else f"死叉第 {n} 天"
    zone = "超買區" if t.k > 80 else "超賣區" if t.k < 20 else "中性區"
    mup = t.macd9 - y.macd9
    if t.macd9 >= 0:
        m_light = "🟢"; m_txt = "零軸上・多方增強" if mup > 0 else "零軸上・多方減弱"
    else:
        m_light = "🔴"; m_txt = "零軸下・跌勢收斂" if mup > 0 else "零軸下・空方增強"
    if t.rsi > 70:
        r_light, r_txt = "🟠", "超買（> 70）"
    elif t.rsi < 30:
        r_light, r_txt = "🔵", "超賣（< 30）"
    else:
        r_light, r_txt = "⚪", "中性（30–70）"
    pad = "　　　 "
    L += ["", "📈 *技術指標*",
          f"{kd_light} KD　K {t.k:.1f} {arr(t.k - y.k)} ／ D {t.d:.1f} {arr(t.d - y.d)}",
          f"{pad}{kd_txt}・{zone}",
          f"{m_light} MACD9　{t.macd9:,.2f} {arr(mup, 2)}",
          f"{pad}{m_txt}",
          f"{r_light} RSI　{t.rsi:.1f} {arr(t.rsi - y.rsi)}",
          f"{pad}{r_txt}"]
    label, adv, kd_note, m = judge(tx)
    L += ["", f"🧭 *多空判斷*：{label}", f"{kd_note}；{m}", f"💡 建議：{adv}",
          "", "⚠️ 以上由指標公式自動計算，非投資建議"]
    if data_day != today:
        L.insert(1, f"（今日尚無資料，以下為 {data_day} 收盤）")
    return "\n".join(L)


if __name__ == "__main__":
    msg = build(wait="--wait" in sys.argv)
    if msg:
        print(msg)
        if "--dry" not in sys.argv:
            from stock_strategies.notify import send_telegram
            send_telegram(msg)
            print("\n已推播到 Telegram")
    if "--pause" in sys.argv:
        input("\n按 Enter 結束")
