import pandas as pd
from tqdm import tqdm
from transformers import pipeline
import torch

# 1) 候選類別（AI 只會從這些中選）
labels = ["手機", "票證", "證件", "現金", "衣物", "雨具", "隨身用品", "配件", "提袋", "其他"]

# 2) 規則表（keyword -> item_category）
RULES_RAW = [
    ("手機殼", "配件"),
    ("證件套", "配件"),
    ("卡套", "配件"),
    ("電子票證", "票證"),
    ("定期票", "票證"),
    ("學生證", "證件"),
    ("身分證", "證件"),
    ("護照", "證件"),
    ("健保卡", "證件"),
    ("駕照", "證件"),
    ("居留證", "證件"),
    ("識別證", "證件"),
    ("小黃卡", "證件"),
    ("悠遊卡", "票證"),
    ("一卡通", "票證"),
    ("電子票證", "票證"),
    ("愛心卡", "票證"),
    ("金融卡", "票證"),
    ("icash", "票證"),
    ("現金", "現金"),
    ("零錢", "現金"),
    ("錢包", "現金"),
    ("鈔", "現金"),
    ("手機", "手機"),
    ("智慧型手機", "手機"),
    ("外套", "衣物"),
    ("襯衫", "衣物"),
    ("衣服", "衣物"),
    ("褲", "衣物"),
    ("折傘", "雨具"),
    ("長傘", "雨具"),
    ("雨傘", "雨具"),
    ("傘", "雨具"),
    ("眼鏡", "隨身用品"),
    ("水壺", "隨身用品"),
    ("水瓶", "隨身用品"),
    ("鑰匙", "隨身用品"),
    ("皮夾", "配件"),
    ("耳機", "配件"),
    ("提袋", "提袋"),
    ("帽子", "配件"),
    ("戒指", "配件"),
    ("保溫瓶", "隨身用品"),
    ("安全帽", "配件"),
    ("便當袋", "提袋"),
    ("紙袋", "提袋"),
    ("白色袋子", "提袋"),
    ("黑色小包", "提袋"),
    ("餐袋", "提袋"),
    ("背包", "提袋"),
]

def prepare_rules(rules_raw):
    # 1) 去重：同 keyword 只保留第一筆
    # 2) keyword 長度由大到小排序，避免「手機殼」先被「手機」吃掉
    seen = set()
    rules = []
    for k, v in rules_raw:
        kw = str(k).strip().lower()
        if not kw or kw in seen:
            continue
        seen.add(kw)
        rules.append((kw, v))
    rules.sort(key=lambda x: len(x[0]), reverse=True)
    return rules

RULES = prepare_rules(RULES_RAW)

def rule_classify(text: str):
    """命中規則回傳類別；否則回傳 None（代表交給 AI）"""
    t = ("" if text is None else str(text)).strip().lower()
    if t == "":
        return "其他"  # 空值直接定義為其他，不用丟 AI
    for kw, cat in RULES:
        if kw in t:
            return cat
    return None

# 3) 讀資料
df = pd.read_excel("遺失物資料集AI測試(en).xlsx")
df.columns = df.columns.str.strip()

# 優先用 propertyName_clean；沒有再用 propertyName
col = "propertyName_clean" if "propertyName_clean" in df.columns else "propertyName"
if col not in df.columns:
    raise KeyError(f"找不到欄位 'propertyName_clean' 或 'propertyName'，目前欄位有：{df.columns.tolist()}")

df[col] = df[col].fillna("").astype(str)

# 4) 先全量跑規則（很快）
tqdm.pandas()
df["item_category_rule"] = df[col].progress_apply(rule_classify)

# 5) AI：全量跑「規則判不出來」的資料
need_ai_mask = df["item_category_rule"].isna()
df["item_category_ai"] = ""  # 全量版：不需要「未跑」標記

print(f"Total rows: {len(df)}")
print(f"Need AI rows (all data): {need_ai_mask.sum()}")

if need_ai_mask.any():
    # --- GPU/速度設定 ---
    device_id = 0 if torch.cuda.is_available() else -1
    dtype = torch.float16 if device_id == 0 else torch.float32

    if device_id == 0:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    print("Device:", "cuda:0" if device_id == 0 else "cpu")
    print("dtype:", dtype)

    clf = pipeline(
        task="zero-shot-classification",
        model="MoritzLaurer/mDeBERTa-v3-base-mnli-xnli",
        device=device_id,
        torch_dtype=dtype,  # GPU 用 fp16
    )

    texts_need_ai = df.loc[need_ai_mask, col].astype(str).str.strip()

    # 去重 + 批次推論（大量加速）
    uniq_texts = sorted(set(t for t in texts_need_ai.tolist() if t))
    print(f"Unique texts to AI: {len(uniq_texts)}")

    pred_map = {}

    # RTX 4060 建議先用 64；若 OOM 就降到 32
    B = 64

    for i in tqdm(range(0, len(uniq_texts), B), desc="Zero-shot batches"):
        batch = uniq_texts[i:i + B]
        with torch.inference_mode():
            batch_out = clf(
                batch,
                candidate_labels=labels,
                hypothesis_template="這個物品屬於{}。",
                truncation=True,
                max_length=128,   # 避免少數超長字串拖慢
                batch_size=B      # 讓 pipeline 也用批次推論
            )
        for t, r in zip(batch, batch_out):
            pred_map[t] = r["labels"][0]

    df.loc[need_ai_mask, "item_category_ai"] = texts_need_ai.map(pred_map).fillna("其他")

# 6) 最終分類：規則優先；規則 None 才用 AI；若 AI 仍沒值就給「其他」
df["item_category_final"] = df["item_category_rule"]
fill_from_ai_mask = df["item_category_final"].isna()
df.loc[fill_from_ai_mask, "item_category_final"] = df.loc[fill_from_ai_mask, "item_category_ai"].replace("", "其他")

# 7) 輸出
out_file = "lost_found_hybrid_rules_then_ai_full.csv"
df.to_csv(out_file, index=False, encoding="utf-8-sig")
print(f"Saved: {out_file}")
