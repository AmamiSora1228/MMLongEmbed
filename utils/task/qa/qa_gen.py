import os, re, json, random, logging
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import shutil

# ================== 🔧 配置 ==================
QA_DATA_DIR = "/storage/lcm_lab/sora/lab/embedding/datasets/MMLongBench/dataset/mmlb_data/documentQA"
TOKEN_DB_PATH = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/length/qa.jsonl"
OUTPUT_BASE_DIR = "/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data/instruction/docs_qa_temp"

DATASET_OFFSET_MAP = {
    "slidevqa": 1, 
    "longdocurl": 0, 
    "mmlongbench-doc": 0, 
    "mmlongbench_doc": 0
}

if os.path.exists(OUTPUT_BASE_DIR):
    shutil.rmtree(OUTPUT_BASE_DIR)

VALID_HOPS = [1] 
TARGET_LENGTHS = [ 1024, 2048,4096,8192, 16384, 28768] 
#, 8192, 16384, 28768

ALLOW_NON_CONSECUTIVE = False
RANDOM_SEED = 42
NEG_TOK_TOL = 0
MAX_NEG = 2
NUM_AUGMENTATIONS = 1  
MAX_POS_TOLERANCE_RATIO = 1
# ============================================

logging.basicConfig(level=logging.INFO, format='%(asctime)s [%(levelname)s] %(message)s')
logger = logging.getLogger(__name__)

def ext_page(path):
    m = re.search(r'[_\-]?(?:page|pg|p)[_\-]?(\d+)', Path(path).stem, re.I)
    if m: return int(m.group(1))
    nums = [int(x) for x in re.findall(r'(?<!\d)\d+(?!\d)', Path(path).stem)]
    if not nums: return None
    res = {720,768,1024,1080,1280,1440,1920,2048,2160,3840,4096}
    f = [n for n in nums if n not in res and n<1000]
    return min(f) if f else next((n for n in reversed(nums) if n<=500), None)

# ================== 🌟 核心：路径强匹配 Token ==================
def load_tdb(p):
    tdb = {}
    path = Path(p)
    files = [path] if path.is_file() else path.rglob("*.json*")
    
    for f in files:
        try:
            with open(f, 'r', encoding='utf-8') as fh:
                for l in fh:
                    l = l.strip()
                    if not l: continue
                    try:
                        d = json.loads(l)
                        # 兼容你提供的新格式
                        img_path = d["query"][0]["image"] 
                        tok_len = d["dataset_infos"]["input_token_length"]
                        tdb[img_path] = tok_len
                    except Exception: 
                        continue
        except Exception as e:
            logger.warning(f"Failed to read TokenDB {f}: {e}")
            
    logger.info(f"💥 Successfully Loaded TokenDB: {len(tdb)} records")
    return tdb

# 🔥 修改1：没找到直接返回 None，彻底放弃 400000000 的补丁
def get_tok(path_str, tdb): 
    if not isinstance(path_str, str): 
        return None
    return tdb.get(path_str)

# 🔥 修改2：只要有一页没找到（包含 None），整个区间的组合直接作废
def comp_tok(paths, tdb): 
    toks = [get_tok(p, tdb) for p in paths]
    if None in toks:
        return None
    return sum(toks)
def generate_unique_negatives_for_query(target_length, doc_name, all_pages, rng, valid_start_indices, tdb, global_seen_ids, ans_set):
    fin_neg = []
    min_nt, max_nt = target_length // 2, target_length
    
    for _ in range(MAX_NEG * 40): 
        if len(fin_neg) >= MAX_NEG: break
        
        ns = rng.choice(valid_start_indices)
        ne = ns
        ct = get_tok(all_pages[ns], tdb)
        
        if ct is None: continue
        
        while ne + 1 < len(all_pages):
            pn, pc = ext_page(all_pages[ne+1]), ext_page(all_pages[ne])
            if pn is not None and pc is not None and pn - pc == 1:
                tk = get_tok(all_pages[ne+1], tdb)
                if tk is not None and ct + tk <= max_nt:
                    ct += tk; ne += 1
                else: break 
            else: break 
                
        if min_nt <= ct <= max_nt:
            neg_physical_pages = frozenset(ext_page(all_pages[i]) for i in range(ns, ne + 1) if ext_page(all_pages[i]) is not None)
                
            # 不完全覆盖答案即可
            if ans_set.issubset(neg_physical_pages):
                continue
                    
            start_p = ext_page(all_pages[ns])
            end_p = ext_page(all_pages[ne])
            neg_id = f"{doc_name}_p{start_p}-{end_p}"
            
            # 🔥 核心：全局严格查重！只有在这个 jsonl 文件里从未出现过的 ID，才被允许加入！
            if neg_id not in global_seen_ids:
                global_seen_ids.add(neg_id)
                fin_neg.append({"s": ns, "e": ne, "tok": ct, "id": neg_id})

    return fin_neg
# ================== 🌟 核心：动态视窗融合与极限去重负样本 ==================
def generate_candidates_for_target(doc_items, tdb, target_length, doc_name, all_pages, rng, valid_start_indices):
    active_windows = []
    all_ans_spans = []
    
    # 1️⃣ 初始化活跃视窗
    for item in doc_items:
        ans_s, ans_e = min(item["idx"]), max(item["idx"])
        
        initial_tok = comp_tok(all_pages[ans_s:ans_e+1], tdb)
        if initial_tok is None or initial_tok > target_length * MAX_POS_TOLERANCE_RATIO:
            continue
            
        has_conflict = False
        for w in active_windows:
            if max(w["s"], ans_s) <= min(w["e"], ans_e):
                has_conflict = True
                break
                
        if has_conflict: continue
            
        all_ans_spans.append((ans_s, ans_e))
        active_windows.append({
            "query_items": [item], 
            "ans_spans": [(ans_s, ans_e)],
            "s": ans_s, "e": ans_e,
            "tok": initial_tok,
            "is_done": False
        })

    # 2️⃣ 带有 ROI 预判的智能扩张逻辑 (包含完美吞并继承)
    while True:
        expandable_windows = [i for i, w in enumerate(active_windows) if not w["is_done"]]
        if not expandable_windows: break
            
        w_idx = rng.choice(expandable_windows)
        w = active_windows[w_idx]
        
        safe_opts, unsafe_opts = [], []
        
        # 探针向左看
        if w["s"] > 0:
            pp, pc = ext_page(all_pages[w["s"]-1]), ext_page(all_pages[w["s"]])
            if pp is not None and pc is not None and pc - pp == 1:
                tk = get_tok(all_pages[w["s"]-1], tdb)
                if tk is not None and w["tok"] + tk <= target_length:
                    new_s, new_e = w["s"] - 1, w["e"]
                    victims = [i for i, other_w in enumerate(active_windows) if i != w_idx and any(new_s <= a_s and new_e >= a_e for a_s, a_e in other_w["ans_spans"])]
                    if not victims: safe_opts.append(('l', new_s, new_e, []))
                    else:
                        temp_tok = comp_tok(all_pages[0:w["e"]+1], tdb)
                        if temp_tok is not None and temp_tok >= target_length: 
                            unsafe_opts.append(('l', new_s, new_e, victims))

        # 探针向右看
        if w["e"] < len(all_pages) - 1:
            pn, pc = ext_page(all_pages[w["e"]+1]), ext_page(all_pages[w["e"]])
            if pn is not None and pc is not None and pn - pc == 1:
                tk = get_tok(all_pages[w["e"]+1], tdb)
                if tk is not None and w["tok"] + tk <= target_length:
                    new_s, new_e = w["s"], w["e"] + 1
                    victims = [i for i, other_w in enumerate(active_windows) if i != w_idx and any(new_s <= a_s and new_e >= a_e for a_s, a_e in other_w["ans_spans"])]
                    if not victims: safe_opts.append(('r', new_s, new_e, []))
                    else:
                        temp_tok = comp_tok(all_pages[w["s"]:len(all_pages)], tdb)
                        if temp_tok is not None and temp_tok >= target_length: 
                            unsafe_opts.append(('r', new_s, new_e, victims))
        
        # 决策与执行
        if safe_opts: direction, new_s, new_e, victims = rng.choice(safe_opts)
        elif unsafe_opts: direction, new_s, new_e, victims = rng.choice(unsafe_opts)
        else:
            w["is_done"] = True 
            continue
            
        # 处理吞并逻辑，完美继承数据
        if victims:
            victims.sort(reverse=True)
            for v_idx in victims:
                victim_w = active_windows.pop(v_idx)
                
                w["query_items"].extend(victim_w["query_items"])
                w["ans_spans"].extend(victim_w["ans_spans"])
                
                for v_ans in victim_w["ans_spans"]:
                    if v_ans in all_ans_spans: all_ans_spans.remove(v_ans) 
                if v_idx < w_idx: w_idx -= 1
            w = active_windows[w_idx]
            
        w["s"], w["e"] = new_s, new_e
        w["tok"] = comp_tok(all_pages[w["s"]:w["e"]+1], tdb)

    fin_neg = []
    min_nt, max_nt = target_length // 2, target_length
    
    # 汇总所有真实答案，用于校验
    all_ans_sets = [set(it["adj"]) for w in active_windows for it in w["query_items"]]
    

    for _ in range(MAX_NEG * 40): 
        if len(fin_neg) >= MAX_NEG: break
        
        ns = rng.choice(valid_start_indices)
        ne = ns
        ct = get_tok(all_pages[ns], tdb)
        
        if ct is None: continue
        
        while ne + 1 < len(all_pages):
            pn, pc = ext_page(all_pages[ne+1]), ext_page(all_pages[ne])
            if pn is not None and pc is not None and pn - pc == 1:
                tk = get_tok(all_pages[ne+1], tdb)
                if tk is not None and ct + tk <= max_nt:
                    ct += tk; ne += 1
                else: break 
            else: break 
                
        if min_nt <= ct <= max_nt:
            neg_physical_pages = frozenset(ext_page(all_pages[i]) for i in range(ns, ne + 1) if ext_page(all_pages[i]) is not None)
                
            # 基础校验：不完全覆盖所有的 ans 即可
            is_valid_neg = True
            for ans_set in all_ans_sets:
                # 如果某一个答案集合完全是这个负样本的子集（即完全覆盖），则不合法
                if ans_set.issubset(neg_physical_pages): 
                    is_valid_neg = False
                    break
    return active_windows

# ================== 主流水线 ==================
def main():
    rng = random.Random(RANDOM_SEED)
    tdb = load_tdb(TOKEN_DB_PATH)

    samples = []
    for f in Path(QA_DATA_DIR).glob("*_K*.jsonl"):
        try:
            with open(f) as fh:
                for l in fh:
                    l = l.strip()
                    if not l: continue
                    try:
                        d = json.loads(l)
                        if "ans_page_list" in d and "page_list" in d: samples.append(d)
                    except Exception: continue
        except Exception as e: logger.warning(f"Failed to read {f}: {e}")
            
    logger.info(f"Loaded QA: {len(samples)}")

    hop_groups = defaultdict(list)
    for s in samples:
        hop = len(s.get("ans_page_list", []))
        if hop in VALID_HOPS: hop_groups[hop].append(s)

    for hop, group in hop_groups.items():
        hdir = Path(OUTPUT_BASE_DIR) / f"hop{hop}"
        hdir.mkdir(parents=True, exist_ok=True)
        
        doc_grp_pure = defaultdict(list)
        for s in group:
            pl = s["page_list"]
            if not pl: continue
            source_name = Path(pl[0]).parts[0].lower()
            offset = DATASET_OFFSET_MAP.get(source_name, 0)
            target_page_nums = set(p + offset for p in s.get("ans_page_list", []))
            ans_paths = [p for p in pl if ext_page(p) in target_page_nums]
            
            if not ans_paths: 
                continue 
                
            true_doc = Path(ans_paths[0]).parent.name 
            pure_pl = [p for p in pl if Path(p).parent.name == true_doc]
            
            pure_idx = []
            for p in ans_paths:
                if p in pure_pl: pure_idx.append(pure_pl.index(p))
                    
            if len(pure_idx) != len(ans_paths): continue
            
            adj_physical = [ext_page(p) for p in ans_paths if ext_page(p) is not None]
            if len(adj_physical) != len(ans_paths): continue
                
            doc_grp_pure[true_doc].append({
                "s": s, "doc": true_doc, "pl": pure_pl, "idx": sorted(pure_idx), "adj": sorted(adj_physical)
            })

        for tgt in TARGET_LENGTHS:
            ofile = hdir / f"{tgt//1024}k.jsonl"
            logger.info(f"Processing hop{hop} -> {tgt//1024}k...")

            out_items = []
            seen_q = set()
            # 🔥 新增：在这个文件的生命周期内，维护一个全局的 ID 黑名单
            global_seen_ids = set() 

            for dname, items in doc_grp_pure.items():
                all_pages = max([it["pl"] for it in items], key=len)
                
                valid_items = []
                for it in items:
                    idx = []
                    for target_p in it["adj"]:
                        for i, p_path in enumerate(all_pages):
                            if ext_page(p_path) == target_p and it["doc"] in Path(p_path).parent.name:
                                idx.append(i); break
                    if len(idx) == len(it["adj"]):
                        it["idx"] = sorted(idx)
                        valid_items.append(it)
                        
                if not valid_items: continue
                valid_items.sort(key=lambda x: min(x["idx"]))
                
                gold_indices = [i for i, p in enumerate(all_pages) if dname in Path(p).parent.name]
                valid_start_indices = gold_indices if gold_indices else range(len(all_pages))
                
                for aug_seed in range(NUM_AUGMENTATIONS):
                    iter_rng = random.Random(RANDOM_SEED + aug_seed + hash(dname) + tgt)
                    
                    # 生成正样本视窗
                    pos_windows = generate_candidates_for_target(
                        valid_items, tdb, tgt, dname, all_pages, iter_rng, valid_start_indices
                    )
                    
                    for wi, w in enumerate(pos_windows):
                        # 🔥 提取当前正样本 ID 并立即加入黑名单
                        pgs = all_pages[w["s"]:w["e"]+1]
                        pos_id = f"{dname}_p{ext_page(pgs[0])}-{ext_page(pgs[-1])}"
                        global_seen_ids.add(pos_id)
                            
                        for it in w["query_items"]:
                            q_text = it["s"]["question"]
                            uid = f"{it['s']['id']}"
                            if uid in seen_q: continue
                            seen_q.add(uid)

                            # 🔥 为这一个具体的 Query 生成绝对不重复的专属负样本！
                            ans_set = set(it["adj"])
                            fin_neg = generate_unique_negatives_for_query(
                                tgt, dname, all_pages, iter_rng, valid_start_indices, tdb, global_seen_ids, ans_set
                            )

                            my_cands, my_ids, my_toks = [], [], []
                            
                            # 装入正样本
                            my_cands.append([{"type": "image", "image": pg} for pg in pgs])
                            my_ids.append(pos_id)
                            my_toks.append(w["tok"])
                            
                            # 装入专属负样本
                            for ng in fin_neg:
                                npgs = all_pages[ng["s"]:ng["e"]+1]
                                my_cands.append([{"type": "image", "image": pg} for pg in npgs])
                                my_ids.append(ng["id"]) 
                                my_toks.append(ng["tok"])

                            out_items.append({
                                "id": uid,
                                "instruction": "Represent this question for retrieval.",
                                "query": [{"type": "text", "text": q_text}],
                                "candidates": my_cands,
                                "metadata": {
                                    "candidate_ids": my_ids,
                                    "ground_truth": my_ids[0],
                                    "source": it["s"].get("source", "unknown"),
                                    "doc_name": dname,
                                    "hop": hop,
                                    "target_length": tgt,
                                    "actual_length": w["tok"],
                                    "original_ans_page_list": it["s"].get("ans_page_list", []),
                                    "adjusted_ans_page_list": it["adj"],
                                    "num_candidates": len(my_cands),
                                    "num_negatives": len(fin_neg), 
                                    "augmentation_id": aug_seed
                                },
                                "dataset_infos": {
                                    "cand_token_lengths": my_toks,
                                    "input_token_length": 0
                                }
                            })

            out_items.sort(key=lambda x: x["metadata"]["actual_length"])
            with open(ofile, 'w', encoding='utf-8') as f:
                for item in out_items: f.write(json.dumps(item, ensure_ascii=False) + '\n')
            logger.info(f"✅ {ofile.name}: {len(out_items)} samples generated.")

    logger.info("🎉 Pipeline finished successfully!")

if __name__ == "__main__":
    main()