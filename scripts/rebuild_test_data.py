#!/usr/bin/env python3
"""
Rebuild test data: 6 entries per task (2 difficulties x 3 lengths), 4 candidates each.
vis_ground tasks use different target_length values from the single source file.
"""
import json, os, shutil
from pathlib import Path

SRC = Path("/storage/lcm_lab/sora/lab/embedding/datasets/MMLongEmbed/data")
DST = Path("/storage/lcm_lab/sora/lab/embedding/MMLongEmbed/data")

ABS_PREFIXES = [
    "/storage/lcm_lab/sora/lab/embedding/datasets/MMLongEmbed/data/images/",
    "/storage/lcm_lab/sora/lab/embedding/datasets/MMLongEmbed/data/video/",
    str(SRC / "images") + "/",
    str(SRC / "video") + "/",
]

# Non-vis_ground: 6 files per task
FILE_TASKS = {
    "log_summar/gov_report": ("instruction/log_summar/gov_report", False),
    "log_summar/mmlongbench": ("instruction/log_summar/mmlongbench", False),
    "mul_reason/mmdocrag": ("instruction/mul_reason/mmdocrag", False),
    "mul_reason/hotpotqa": ("instruction/mul_reason/hotpotqa", False),
    "tem_summar/activitynet": ("instruction/tem_summar/activitynet", True),
    "tem_summar/youkudc": ("instruction/tem_summar/youkudc", True),
}

# vis_ground: single file, pick by target_length
VISTASKS = {
    "vis_ground/needlebench": "instruction/vis_ground/needlebench/needlebench.jsonl",
    "vis_ground/mmniah": "instruction/vis_ground/mmniah/mmniah.jsonl",
}


def collect_paths(items):
    """Extract (kind, path) from content dicts."""
    out = []
    if isinstance(items, dict):
        items = [items]
    for item in items:
        if not isinstance(item, dict):
            continue
        t = item.get("type", "")
        if t == "image":
            p = item.get("image") or item.get("image_url")
        elif t == "video":
            p = item.get("video") or item.get("video_url")
        else:
            continue
        if p:
            out.append((t, p))
    return out


def resolve_src(path, is_video):
    base = SRC / ("video" if is_video else "images")
    for prefix in ABS_PREFIXES:
        if path.startswith(prefix):
            p = base / path[len(prefix):]
            if p.exists():
                return p
    p = base / path
    return p if p.exists() else None


def make_relative(path):
    for prefix in ABS_PREFIXES:
        if path.startswith(prefix):
            return path[len(prefix):]
    return path


def fix_item(item, is_video):
    if not isinstance(item, dict):
        return item
    t = item.get("type", "")
    key_map = {"image": ("image", "image_url"), "video": ("video", "video_url")}
    for key in key_map.get(t, ()):
        if key in item and item[key]:
            item[key] = make_relative(item[key])
    if t == "video":
        item["sample_fps"] = 1
        item["max_frames"] = 10
    return item


def fix_candidate(cand, is_video):
    """Fix paths in a candidate (which may be a dict or list of dicts)."""
    if isinstance(cand, dict):
        fix_item(cand, is_video)
        return cand
    if isinstance(cand, list):
        for c in cand:
            fix_item(c, is_video)
        return cand
    return cand


def process_entry(entry, is_video, max_cands=4):
    """Process a single entry: limit to 4 candidates, fix paths, collect copy tasks."""
    meta = entry.get("metadata", {})
    cids = meta.get("candidate_ids", [])[:max_cands]
    candidates = entry.get("candidates", [])[:max_cands]
    meta["candidate_ids"] = cids
    entry["candidates"] = candidates
    entry["metadata"] = meta

    # Collect copy jobs
    copies = []
    for q in entry.get("query", []):
        copies.extend(collect_paths(q))
    for cand in candidates:
        if isinstance(cand, list):
            for c in cand:
                copies.extend(collect_paths(c))
        elif isinstance(cand, dict):
            copies.extend(collect_paths(cand))

    # Fix paths
    for q in entry.get("query", []):
        fix_item(q, is_video)
    for i, cand in enumerate(candidates):
        candidates[i] = fix_candidate(cand, is_video)
    entry["candidates"] = candidates

    return entry, copies


def do_copies(copies, copied):
    """Copy image/video files to DST, return number copied."""
    n = 0
    for kind, path in copies:
        if path in copied:
            continue
        is_v = (kind == "video")
        src = resolve_src(path, is_v)
        if not src or not src.exists():
            continue
        rel = make_relative(path)
        dst = (DST / ("video" if is_v else "images")) / rel
        if dst.exists():
            copied.add(path)
            continue
        os.makedirs(dst.parent, exist_ok=True)
        shutil.copy2(src, dst)
        copied.add(path)
        n += 1
    return n


def main():
    total_copied = 0
    copied = set()

    # ---- Non-vis_ground tasks (6 files each) ----
    for task_key, (rel_dir, is_video) in FILE_TASKS.items():
        dst_dir = DST / rel_dir
        entries = []
        for diff in ["easy", "hard"]:
            for length in ["8k", "16k", "32k"]:
                src_file = SRC / rel_dir / f"{diff}{length}.jsonl"
                if not src_file.exists():
                    continue
                with open(src_file) as f:
                    entry = json.loads(f.readline())
                entry, copies = process_entry(entry, is_video)
                n = do_copies(copies, copied)
                total_copied += n
                entries.append(entry)
                print(f"  {task_key}/{diff}{length}: id={entry['id']}, "
                      f"cands={len(entry['candidates'])}, files={n}")

        dst_file = dst_dir / "test.jsonl"
        with open(dst_file, "w") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"  -> {dst_file} ({len(entries)} entries)\n")

    # ---- vis_ground tasks ----
    for task_key, src_rel in VISTASKS.items():
        dst_dir = DST / os.path.dirname(src_rel)
        src_file = SRC / src_rel
        with open(src_file) as f:
            all_data = [json.loads(l) for l in f if l.strip()]

        # Group by target_length to pick 6 entries at different lengths
        by_len = {}
        for d in all_data:
            tl = d.get("metadata", {}).get("target_length", 0)
            by_len.setdefault(tl, []).append(d)

        # Sort unique lengths and pick 6 evenly spaced
        uniq_lens = sorted(by_len.keys())
        if len(uniq_lens) >= 6:
            idxs = [int(i * (len(uniq_lens) - 1) / 5) for i in range(6)]
        else:
            idxs = list(range(len(uniq_lens)))

        entries = []
        for idx in idxs:
            tl = uniq_lens[idx]
            entry = by_len[tl][0]

            # Build 4-candidate entry from matching source entries
            cids = entry["metadata"]["candidate_ids"][:4]
            id_to_cand = {}
            for d in all_data:
                if d["id"] in cids and d.get("candidates"):
                    id_to_cand[d["id"]] = d["candidates"][0]
                if len(id_to_cand) >= 4:
                    break
            entry["candidates"] = [id_to_cand[cid] for cid in cids if cid in id_to_cand]
            entry["metadata"]["candidate_ids"] = cids
            # ground_truth = first candidate_id
            entry["metadata"]["ground_truth"] = cids[0] if cids else entry["metadata"].get("ground_truth")

            entry, copies = process_entry(entry, False)
            n = do_copies(copies, copied)
            total_copied += n
            entries.append(entry)
            actual_len = entry.get("metadata", {}).get("target_length", "?")
            print(f"  {task_key}/len={actual_len}: id={entry['id']}, "
                  f"cands={len(entry['candidates'])}, files={n}")

        dst_file = dst_dir / "test.jsonl"
        with open(dst_file, "w") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        print(f"  -> {dst_file} ({len(entries)} entries)\n")

    print(f"Done. Total files copied: {total_copied}")


if __name__ == "__main__":
    main()