# ==================== 商业航天量化监测系统 ====================
# 六板块 Panic Index + 轮动信号 + Server酱推送 + 模拟快照
# 适配 GitHub Actions

import argparse
import json
import os
import time
import traceback
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import requests
import schedule

# 设置时区
os.environ.setdefault('TZ', 'Asia/Shanghai')

# ==================== 配置 ====================
DATA_DIR = Path("data")
DATA_DIR.mkdir(exist_ok=True)
SECTOR_DAILY_DIR = DATA_DIR / "sector_daily"
SECTOR_DAILY_DIR.mkdir(exist_ok=True)
SIM_SNAPSHOT_FILE = DATA_DIR / "sim_snapshot.json"
LAST_PUSH_FILE = DATA_DIR / "last_push.json"

# 推送冷却（秒）
PUSH_COOLDOWN = 4 * 3600

# Panic 阈值
BUY_TH = 30
SELL_TH = 70

# 轮动参数
ROTATION_LOOKBACK = 20
ROTATION_SELL_ZONE = 60
ROTATION_BUY_ZONE = 40

# Server酱
SERVERCHAN_SENDKEY = os.environ.get("SERVERCHAN_SENDKEY", "")

# 模拟快照配置
SIM_AUTO_REFRESH = True
SIM_SNAPSHOT_DEFAULT = {
    "商业航天": {"close": 1510.40, "panic": 46.2, "delta_20": -5.8, "pct_rank": 0.35, "date": "2026-12-16"},
    "半导体":   {"close": 10192.51, "panic": 42.8, "delta_20": -2.1, "pct_rank": 0.28, "date": "2026-12-16"},
    "新能源":   {"close": 4413.70, "panic": 38.5, "delta_20": -1.8, "pct_rank": 0.22, "date": "2026-12-16"},
    "核能":     {"close": 3884.11, "panic": 31.6, "delta_20": -3.2, "pct_rank": 0.15, "date": "2026-12-16"},
    "消费":     {"close": 919.87,  "panic": 52.3, "delta_20": 8.6,  "pct_rank": 0.48, "date": "2026-12-16"},
    "红利低波": {"close": 11286.74,"panic": 18.5, "delta_20": -0.5, "pct_rank": 0.03, "date": "2026-12-16"},
}

# 板块配置
SECTORS = {
    "商业航天": {"type": "concept",  "name": "商业航天",     "color": "red"},
    "半导体":   {"type": "industry", "name": "半导体及元件", "color": "blue"},
    "新能源":   {"type": "concept",  "name": "新能源汽车",   "color": "green"},
    "核能":     {"type": "concept",  "name": "核电核能",     "color": "orange"},
    "消费":     {"type": "concept",  "name": "大消费",       "color": "purple"},
    "红利低波": {"type": "index",    "name": "H30269",       "color": "brown"},
}

ROTATION_CROSS_PAIRS = [
    ("商业航天", "核能"),
    ("商业航天", "半导体"),
    ("半导体", "核能"),
    ("新能源", "核能"),
    ("商业航天", "红利低波"),
    ("消费", "红利低波"),
    ("新能源", "红利低波"),
]

# ==================== 日志 ====================
import logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(DATA_DIR / 'monitor.log', encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ==================== 工具 ====================
def safe_float(x):
    try:
        return float(x)
    except:
        return np.nan

# ==================== 数据拉取 ====================
def fetch_sector_daily(sector_name, sector_type):
    """通用板块日线拉取"""
    try:
        import akshare as ak
    except ImportError:
        logger.error("akshare 未安装")
        return pd.DataFrame()
    
    try:
        if sector_type == "concept":
            try:
                df = ak.stock_board_concept_hist_em(symbol=sector_name, period="daily", adjust="qfq")
            except Exception:
                alias = {"核电核能": "核电", "大消费": "消费"}
                df = ak.stock_board_concept_hist_em(symbol=alias.get(sector_name, sector_name), period="daily", adjust="qfq")
        elif sector_type == "industry":
            df = ak.stock_board_industry_index_ths(
                symbol=sector_name,
                start_date=(datetime.now() - timedelta(days=400)).strftime("%Y%m%d"),
                end_date=datetime.now().strftime("%Y%m%d")
            )
        elif sector_type == "index":
            df = ak.index_zh_a_hist(
                symbol=sector_name, period="daily",
                start_date=(datetime.now() - timedelta(days=400)).strftime("%Y%m%d"),
                end_date=datetime.now().strftime("%Y%m%d")
            )
        else:
            return pd.DataFrame()

        df["日期"] = pd.to_datetime(df["日期"] if "日期" in df.columns else df.index)
        rename_map = {"收盘": "close", "换手率": "turn"}
        df = df.rename(columns={k: v for k, v in rename_map.items() if k in df.columns})
        if "turn" not in df.columns:
            df["turn"] = 0.0
        return df[["日期", "close", "turn"]].sort_values("日期").dropna(subset=["close"])
    except Exception as e:
        logger.error(f"❌ {sector_name} 拉取失败: {e}")
        return pd.DataFrame()

# ==================== Panic 计算 ====================
def compute_panic_for_sector(df, sector_name):
    """计算单板块 Panic 序列"""
    if df.empty or len(df) < 21:
        return pd.DataFrame()
    
    df = df.copy()
    df["ret"] = df["close"].pct_change()
    df["vol_20"] = df["ret"].rolling(20).std() * np.sqrt(252)
    df["drawdown"] = (df["close"] / df["close"].cummax()) - 1
    
    # 滚动分位
    for i in range(252, len(df)):
        window = df.iloc[i-251:i+1]
        vol_rank = (df["vol_20"].iloc[i] >= window["vol_20"]).mean()
        dd_rank = (abs(df["drawdown"].iloc[i]) >= abs(window["drawdown"])).mean()
        turn_rank = (df["turn"].iloc[i] <= window["turn"]).mean() if "turn" in df.columns else 0.5
        df.loc[df.index[i], "panic"] = 60 * vol_rank + 25 * dd_rank + 15 * turn_rank
    
    return df

# ==================== Server酱推送 ====================
class Push:
    def __init__(self, sendkey):
        self.sendkey = sendkey
        self.last_push = self._load_last_push()
    
    def _load_last_push(self):
        if LAST_PUSH_FILE.exists():
            try:
                return json.loads(LAST_PUSH_FILE.read_text(encoding='utf-8'))
            except:
                return {}
        return {}
    
    def _save_last_push(self):
        LAST_PUSH_FILE.write_text(json.dumps(self.last_push, ensure_ascii=False), encoding='utf-8')
    
    def push(self, title, desp="", direction="general"):
        if not self.sendkey:
            logger.warning("⚠️ SERVERCHAN_SENDKEY 未配置，跳过推送")
            return
        
        now = time.time()
        last_time = self.last_push.get(direction, 0)
        if now - last_time < PUSH_COOLDOWN:
            logger.info(f"⏸️ 推送冷却中（{direction}），距上次 {int(now-last_time)}s")
            return
        
        try:
            url = f"https://sctapi.ftqq.com/{self.sendkey}.send"
            resp = requests.post(url, data={"title": title, "desp": desp}, timeout=10)
            if resp.status_code == 200 and resp.json().get("code") == 0:
                logger.info(f"✅ 推送成功: {title}")
                self.last_push[direction] = now
                self._save_last_push()
            else:
                logger.error(f"❌ 推送失败: {resp.text}")
        except Exception as e:
            logger.error(f"❌ 推送异常: {e}")

pusher = Push(SERVERCHAN_SENDKEY)

# ==================== 快照管理 ====================
def load_sim_snapshot():
    if SIM_SNAPSHOT_FILE.exists():
        try:
            raw = json.loads(SIM_SNAPSHOT_FILE.read_text(encoding='utf-8'))
            if "_meta" in raw:
                meta = raw.pop("_meta")
                logger.info(f"📋 快照元信息: source={meta.get('source')} refreshed_at={meta.get('refreshed_at')} data_date={meta.get('data_date')}")
                return raw
            return raw
        except Exception as e:
            logger.warning(f"⚠️ 快照读取失败: {e}")
    return {k: v.copy() for k, v in SIM_SNAPSHOT_DEFAULT.items()}

def save_sim_snapshot(snapshot, source="manual"):
    try:
        dates = [v.get("date", "") for v in snapshot.values() if isinstance(v, dict) and "date" in v]
        data_date = max(dates) if dates else datetime.now().strftime("%Y-%m-%d")
        payload = {
            "_meta": {
                "refreshed_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                "source": source,
                "version": 3,
                "data_date": data_date,
            }
        }
        for k, v in snapshot.items():
            if not k.startswith("_"):
                payload[k] = v
        SIM_SNAPSHOT_FILE.write_text(json.dumps(payload, ensure_ascii=False, indent=2, default=str), encoding='utf-8')
        logger.info(f"✅ 快照已保存 (source={source})")
    except Exception as e:
        logger.error(f"❌ 快照保存失败: {e}")

def refresh_sim_snapshot_from_live():
    if not SIM_AUTO_REFRESH:
        return load_sim_snapshot()
    logger.info("🔄 刷新模拟快照（实盘数据）...")
    new_snapshot = {}
    for sector, cfg in SECTORS.items():
        try:
            df = fetch_sector_daily(cfg["name"], cfg["type"])
            if df.empty or len(df) < 21:
                old = load_sim_snapshot().get(sector, {})
                if old: new_snapshot[sector] = old
                continue
            df_panic = compute_panic_for_sector(df, sector)
            if df_panic.empty:
                continue
            latest = df_panic.iloc[-1]
            prev = df_panic.iloc[-21] if len(df_panic) > 20 else latest
            pct_rank = float((df_panic["panic"] <= latest["panic"]).mean())
            new_snapshot[sector] = {
                "close": round(float(latest["close"]), 2),
                "panic": round(float(latest["panic"]), 2),
                "delta_20": round(float(latest["panic"] - prev["panic"]), 2),
                "pct_rank": round(pct_rank, 2),
                "date": str(latest["日期"])[:10],
            }
        except Exception as e:
            logger.error(f"❌ {sector} 快照失败: {e}")
            old = load_sim_snapshot().get(sector, {})
            if old: new_snapshot[sector] = old
    save_sim_snapshot(new_snapshot, source="live")
    return new_snapshot

def refresh_sim_snapshot_from_backtest():
    if not SIM_AUTO_REFRESH:
        return
    logger.info("🔄 从回测结果刷新快照...")
    new_snapshot = {}
    for sector, cfg in SECTORS.items():
        try:
            df = fetch_sector_daily(cfg["name"], cfg["type"])
            if df.empty or len(df) < 21:
                continue
            df_panic = compute_panic_for_sector(df, sector)
            if df_panic.empty:
                continue
            latest = df_panic.iloc[-1]
            prev = df_panic.iloc[-21] if len(df_panic) > 20 else latest
            pct_rank = float((df_panic["panic"] <= latest["panic"]).mean())
            new_snapshot[sector] = {
                "close": round(float(latest["close"]), 2),
                "panic": round(float(latest["panic"]), 2),
                "delta_20": round(float(latest["panic"] - prev["panic"]), 2),
                "pct_rank": round(pct_rank, 2),
                "date": str(latest["日期"])[:10],
            }
        except Exception as e:
            logger.error(f"❌ {sector} 回测快照失败: {e}")
    save_sim_snapshot(new_snapshot, source="backtest")

# ==================== 模拟推送 ====================
def simulate_push(session="盘前", intraday=False):
    snapshot = load_sim_snapshot()
    meta = {}
    if SIM_SNAPSHOT_FILE.exists():
        try:
            raw = json.loads(SIM_SNAPSHOT_FILE.read_text(encoding='utf-8'))
            meta = raw.get("_meta", {})
        except:
            pass
    
    date_str = meta.get("data_date", snapshot.get("商业航天", {}).get("date", datetime.now().strftime("%Y-%m-%d")))
    source_label = {"live": "实盘更新", "backtest": "回测结果", "manual": "手动刷新"}.get(meta.get("source", ""), "未知")
    tag = "盘中" if intraday else session
    
    # 表格
    lines = []
    lines.append("| 板块 | Panic | 20日变化 | 历史分位 | 状态 | 收盘 |")
    lines.append("|------|-------|----------|----------|------|------|")
    for s, d in sorted(snapshot.items(), key=lambda x: x[1].get("panic", 0), reverse=True):
        if not isinstance(d, dict): continue
        p = d.get("panic", 0)
        status = "🔴高" if p > SELL_TH else ("🟢低" if p < BUY_TH else "⚪中")
        delta = d.get("delta_20", 0)
        delta_str = f"{'+' if delta > 0 else ''}{delta:.1f}"
        lines.append(f"| {s} | **{p:.1f}** | {delta_str} | {d.get('pct_rank',0):.0%} | {status} | {d.get('close',0):.2f} |")
    
    # 信号
    sig_lines = []
    for s, d in snapshot.items():
        if not isinstance(d, dict): continue
        p = d.get("panic", 0)
        delta = d.get("delta_20", 0)
        if p > ROTATION_SELL_ZONE and delta > 10:
            sig_lines.append(f"- 🔴 **{s}** 恐慌升温(+{delta:.1f})")
        elif p < ROTATION_BUY_ZONE and delta < -5:
            sig_lines.append(f"- 🟢 **{s}** 恐慌退潮({delta:.1f})")
    
    if snapshot.get("消费", {}).get("delta_20", 0) > 5:
        sig_lines.append(f"- ⚠️ **大消费** 异常升温")
    if not sig_lines:
        sig_lines.append("- ⚪ 无明显信号")
    
    # 核能
    nuclear = snapshot.get("核能", {})
    np_val = nuclear.get("panic", 0)
    if np_val > SELL_TH: nuclear_alert = f"🔴 Panic={np_val:.1f} > {SELL_TH}"
    elif np_val < BUY_TH: nuclear_alert = f"🟢 Panic={np_val:.1f} < {BUY_TH}"
    else: nuclear_alert = f"🟡 Panic={np_val:.1f} 临界区"
    
    desp = f"""## 📊 六板块 Panic（{'盘中' if intraday else session}）

> {'⚡ 盘中数据' if intraday else '🎮 快照数据'} | 来源:{source_label} | 截止:{date_str}

{chr(10).join(lines)}

### 📡 信号
{chr(10).join(sig_lines)}

### ☢️ 核能
- {nuclear_alert}
"""
    
    if intraday: title_tag = "⚡[盘中]"
    elif session == "盘前": title_tag = "🌅[盘前]"
    elif session == "开盘": title_tag = "🔔[开盘]"
    else: title_tag = f"🎮[{session}]"
    
    lowest = min((k for k in snapshot if isinstance(snapshot[k], dict)), key=lambda x: snapshot[x].get("panic", 999))
    pusher.push(f"{title_tag}六板块｜最低:{lowest}", desp=desp, direction="simulate")
    print(desp)

def simulate_push_live():
    refresh_sim_snapshot_from_live()
    simulate_push(session="盘中", intraday=True)

# ==================== 实盘更新 ====================
def daily_update(refresh_snapshot=True):
    logger.info("📊 开始实盘更新...")
    for sector, cfg in SECTORS.items():
        df = fetch_sector_daily(cfg["name"], cfg["type"])
        if not df.empty:
            logger.info(f"  {sector}: 最新收盘 {df.iloc[-1]['close']:.2f}")
    
    if refresh_snapshot and SIM_AUTO_REFRESH:
        refresh_sim_snapshot_from_live()
    logger.info("✅ 实盘更新完成")

def run_backtest():
    logger.info("📈 运行回测...")
    refresh_sim_snapshot_from_backtest()
    logger.info("✅ 回测完成")

# ==================== 入口 ====================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="六板块 Panic Index")
    parser.add_argument("cmd", nargs="?", default="update", choices=["update", "backtest", "all", "simulate", "refresh-sim"])
    parser.add_argument("--session", default="盘前")
    parser.add_argument("--intraday", action="store_true")
    args = parser.parse_args()

    if args.cmd == "update":
        daily_update()
    elif args.cmd == "backtest":
        run_backtest()
    elif args.cmd == "all":
        daily_update(refresh_snapshot=False)
        run_backtest()
    elif args.cmd == "simulate":
        if args.intraday:
            simulate_push_live()
        else:
            simulate_push(session=args.session)
    elif args.cmd == "refresh-sim":
        refresh_sim_snapshot_from_live()