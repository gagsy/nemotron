# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║  NEMOTRON REASONING CHALLENGE — MAMBA-SAFE OFFLINE NOTEBOOK                 ║
# ║  Handles Nemotron-H hybrid architecture without cutlass/mamba_ssm           ║
# ║  Three model-loading fallbacks · Robust classifier · Solver-first           ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

# ═══════════════════════════════════════════════════════════════════════════════
#  IMPORTANT — Architecture context
# ═══════════════════════════════════════════════════════════════════════════════
#  The model is Nemotron-H — a hybrid Mamba-Transformer.
#  ~60-70% of layers are Mamba2 SSM blocks (need cutlass+mamba_ssm for speed)
#  ~30-40% are attention blocks (work with stock transformers)
#
#  Kaggle's Blackwell image lacks: cutlass, mamba_ssm, causal-conv1d
#  This notebook handles it via three fallbacks tried in order:
#    1. NVIDIA Utility Script (if it provides a model loader)
#    2. use_mamba_kernels=False (pure-PyTorch SSM, slow but works)
#    3. Custom pre-import patch (disables mamba_ssm so the model loads)
#
#  Score impact: option 1 is fastest, option 2 is correct but slow,
#  option 3 is a last-resort. All produce identical gradients/outputs.
# ═══════════════════════════════════════════════════════════════════════════════


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 1 — Environment & offline guards
# ─────────────────────────────────────────────────────────────────────────────
# %%
import os, sys, time, gc, warnings, glob, json, math, random, re, importlib
warnings.filterwarnings("ignore")
os.environ["TRANSFORMERS_OFFLINE"]   = "1"
os.environ["HF_HUB_OFFLINE"]         = "1"
os.environ["HF_DATASETS_OFFLINE"]    = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

t_start = time.time()

import torch
import numpy as np
import pandas as pd
from collections import defaultdict, Counter
from pathlib import Path
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from tqdm.auto import tqdm

print(f"PyTorch        : {torch.__version__}")
print(f"CUDA available : {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU            : {torch.cuda.get_device_name(0)}")
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    print(f"VRAM           : {vram_gb:.1f} GB")
    cc = torch.cuda.get_device_capability(0)
    print(f"Compute cap    : sm_{cc[0]}{cc[1]}")

# Check what reasoning libs are present
print("\nLibrary inventory:")
for mod in ["transformers", "peft", "datasets", "accelerate",
            "mamba_ssm", "causal_conv1d", "cutlass", "triton"]:
    try:
        m = importlib.import_module(mod)
        v = getattr(m, "__version__", "installed")
        print(f"  ✅ {mod:<16} {v}")
    except (ImportError, Exception) as e:
        print(f"  ❌ {mod:<16} {type(e).__name__}: {str(e)[:60]}")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 2 — Discover NVIDIA Utility Script (option 1 source)
# ─────────────────────────────────────────────────────────────────────────────
# %%
def discover_utility_script():
    """
    The competition attaches an 'NVIDIA Utility Script' which may contain
    a supported model loader. Check for it in standard Kaggle locations.
    """
    candidates = []
    # Utility scripts on Kaggle are mounted under /kaggle/usr/lib/<script-id>/
    for p in glob.glob("/kaggle/usr/lib/*/*.py"):
        candidates.append(p)
    # Or under /kaggle/input/ if attached as a dataset
    for p in glob.glob("/kaggle/input/*nvidia*/*.py"):
        candidates.append(p)
    for p in glob.glob("/kaggle/input/*utility*/*.py"):
        candidates.append(p)

    if not candidates:
        print("  No utility scripts found in /kaggle/usr/lib/ or /kaggle/input/")
        return None

    print("Utility scripts found:")
    for c in candidates:
        sz = os.path.getsize(c)
        print(f"  {c}  ({sz} bytes)")
        # Peek inside for a load_model() function
        try:
            with open(c, encoding="utf-8", errors="ignore") as f:
                src = f.read()
            for hint in ["load_model", "get_model", "build_model", "from_pretrained"]:
                if hint in src:
                    print(f"    🔑 contains '{hint}'")
        except Exception:
            pass
    return candidates

util_scripts = discover_utility_script()
# Add their parent dirs to sys.path so they can be imported as modules
if util_scripts:
    for s in util_scripts:
        d = os.path.dirname(s)
        if d not in sys.path:
            sys.path.insert(0, d)


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 3 — Configuration
# ─────────────────────────────────────────────────────────────────────────────
# %%
@dataclass
class Config:
    data_dir: Path = Path("/kaggle/input/nvidia-nemotron-3-reasoning-challenge")
    model_search_paths: List[str] = field(default_factory=lambda: [
        "/kaggle/input/nemotron-3-nano-30b-a3b-bf16",
        "/kaggle/input/Nemotron-3-Nano-30B-A3B-BF16",
        "/kaggle/input/nemotron-3-nano-30b",
        "/kaggle/input/nvidia-nemotron-3-nano-30b-a3b-bf16",
    ])
    work_dir:        Path = Path("/kaggle/working")
    adapter_dir:     Path = Path("/kaggle/working/adapter")
    sub_stage1_path: Path = Path("/kaggle/working/submission_stage1_solvers.csv")
    sub_final_path:  Path = Path("/kaggle/working/submission.csv")

    # Conservative LoRA for slow Mamba-fallback path
    lora_r:                       int   = 32   # Down from 128: fallback is slow
    lora_alpha:                   int   = 64
    lora_dropout:                 float = 0.05
    max_seq_length:               int   = 2048  # Down from 4096 to keep speed
    per_device_train_batch_size:  int   = 1
    gradient_accumulation_steps:  int   = 8
    num_train_epochs:             int   = 1
    learning_rate:                float = 2e-4
    warmup_ratio:                 float = 0.05

    max_new_tokens: int   = 768
    temperature:    float = 0.3
    top_p:          float = 0.9
    num_votes:      int   = 3

    # Time budgets — fallback path is slow, so reduce LLM budgets
    stage2_max_hours: int = 8     # Up from 5: BF16 fallback is slower
    stage3_max_hours: int = 16    # Down from 18: leave buffer

cfg = Config()
cfg.adapter_dir.mkdir(parents=True, exist_ok=True)


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 4 — Load data
# ─────────────────────────────────────────────────────────────────────────────
# %%
def load_data(data_dir: Path):
    train_path = data_dir / "train.csv"
    test_path  = data_dir / "test.csv"
    if not train_path.exists():
        for c in glob.glob("/kaggle/input/*/train.csv"):
            train_path = Path(c); test_path = train_path.parent / "test.csv"
            break
    train_df = pd.read_csv(train_path)
    test_df  = pd.read_csv(test_path) if test_path.exists() else None
    print(f"Train: {train_df.shape}  cols={list(train_df.columns)}")
    if test_df is not None:
        print(f"Test : {test_df.shape}  cols={list(test_df.columns)}")
    return train_df, test_df

train_df, test_df = load_data(cfg.data_dir)


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 5 — Find model path
# ─────────────────────────────────────────────────────────────────────────────
# %%
def find_kaggle_model() -> str:
    for p in cfg.model_search_paths:
        if os.path.isfile(os.path.join(p, "config.json")):
            return p
    for cfg_path in glob.glob("/kaggle/input/**/config.json", recursive=True):
        d = os.path.dirname(cfg_path)
        if any(os.path.exists(os.path.join(d, f)) for f in [
            "tokenizer.json", "tokenizer_config.json",
            "model.safetensors.index.json", "pytorch_model.bin.index.json",
        ]):
            return d
    raise FileNotFoundError("Nemotron model not found in /kaggle/input/")

MODEL_PATH = find_kaggle_model()
print(f"Model path: {MODEL_PATH}")

# Inspect config to confirm architecture
import json
with open(os.path.join(MODEL_PATH, "config.json")) as f:
    model_config = json.load(f)
print(f"Architecture : {model_config.get('architectures', ['unknown'])}")
print(f"Model type   : {model_config.get('model_type', 'unknown')}")
# Look for Mamba-specific config keys
mamba_keys = [k for k in model_config.keys() if "mamba" in k.lower() or "ssm" in k.lower()]
if mamba_keys:
    print(f"Mamba config keys: {mamba_keys}")
    print("  → This is a hybrid Mamba-Transformer (Nemotron-H)")
    print("  → Will use fallback loading path (no cutlass needed)")


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 6 — ROBUST prompt parser (fixes the cipher/gravity-only bug)
# ─────────────────────────────────────────────────────────────────────────────
# %%
def parse_prompt(prompt: str) -> Dict:
    """
    Robust Wonderland-format parser. Recognises:
      'This is a sample input.' / 'This is a sample output.' / 'This is your input.'
    Plus variants without 'This is'.
    Captures lines like 'NN value' or 'NN value -> output'.
    """
    if not isinstance(prompt, str):
        return {"examples": [], "test_inputs": [], "raw_prompt": ""}
    lines = prompt.split("\n")
    section = None
    sample_inputs, sample_outputs, test_inputs = [], [], []
    for line in lines:
        s = line.strip()
        if not s: continue
        low = s.lower()
        # Section headers (multiple variants)
        if "sample input" in low or "sample inputs" in low:
            section = "si"; continue
        if "sample output" in low or "sample outputs" in low:
            section = "so"; continue
        if "your input" in low or "test input" in low or "input is" in low:
            section = "ti"; continue
        # Data line: NN value [-> output]
        m = re.match(r"^(\d{1,4})\s+(.+)$", s)
        if not m: continue
        idx = int(m.group(1)); rest = m.group(2).strip()
        if "->" in rest:
            parts = [p.strip() for p in rest.split("->")]
            if section == "so":
                sample_outputs.append((idx, parts[-1]))
            else:
                sample_inputs.append((idx, parts[0]))
                sample_outputs.append((idx, parts[-1]))
        else:
            if   section == "si": sample_inputs.append((idx, rest))
            elif section == "so": sample_outputs.append((idx, rest))
            elif section == "ti": test_inputs.append((idx, rest))
    si_dict, so_dict = dict(sample_inputs), dict(sample_outputs)
    examples = [(si_dict[k], so_dict[k]) for k in sorted(set(si_dict) & set(so_dict))]
    return {"examples": examples, "test_inputs": test_inputs, "raw_prompt": prompt}


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 7 — IMPROVED classifier (uses BOTH examples and answer when available)
# ─────────────────────────────────────────────────────────────────────────────
# %%
def _looks_binary8(s: str) -> bool:
    return bool(re.fullmatch(r"[01]{8}", str(s).strip()))

def _looks_roman(s: str) -> bool:
    return bool(re.fullmatch(r"[IVXLCDM]+", str(s).strip().upper())) and len(str(s).strip()) > 0

def _looks_arabic(s: str) -> bool:
    return bool(re.fullmatch(r"\d+", str(s).strip()))

def _looks_float(s: str) -> bool:
    try: float(str(s).strip()); return True
    except (ValueError, TypeError): return False

def _looks_eq_op(s: str) -> bool:
    return bool(re.fullmatch(r"\d+\D+\d+", str(s).strip()))

def _looks_alpha_words(s: str) -> bool:
    """Cipher-style: alphabetic word(s) possibly with spaces."""
    s = str(s).strip()
    return bool(re.fullmatch(r"[a-zA-Z\s]+", s)) and len(s) >= 2

def classify_prompt(prompt: str, parsed: Optional[Dict] = None,
                    gold_answer: Optional[str] = None) -> str:
    """
    Classification using EXAMPLE pairs AND (optionally) the gold answer.
    Returns one of: bit_manipulation, numeral, gravity, unit_conversion,
                    cryptarithm_deduce, equation_numeric_deduce, cipher.
    """
    if parsed is None: parsed = parse_prompt(prompt)
    text = prompt.lower()
    exs  = parsed.get("examples", [])
    test_inputs = parsed.get("test_inputs", [])

    # Look across MULTIPLE examples to vote — single-example check was buggy
    if exs:
        votes = Counter()
        for a, b in exs[:5]:                  # check up to 5 examples
            sa, sb = str(a).strip(), str(b).strip()
            if _looks_binary8(sa) and _looks_binary8(sb):
                votes["bit_manipulation"] += 1
            elif _looks_arabic(sa) and _looks_roman(sb):
                votes["numeral"] += 1
            elif _looks_roman(sa) and _looks_arabic(sb):
                votes["numeral"] += 1
            elif _looks_arabic(sa) and re.fullmatch(r"[0-9A-F]+", sb.upper()) and not sb.isdigit():
                votes["numeral"] += 1   # hex
            elif _looks_arabic(sa) and re.fullmatch(r"[01]+", sb) and not _looks_binary8(sb):
                votes["numeral"] += 1   # binary
            elif _looks_eq_op(sa) and _looks_arabic(sb):
                votes["equation_numeric_deduce"] += 1
            elif len(sa) == 5 and not sa.isalnum() and len(sb) == 4:
                votes["cryptarithm_deduce"] += 1
            elif _looks_float(sa) and _looks_float(sb):
                # Could be gravity OR unit_conversion. Disambiguate via text:
                if "gravity" in text or "fall" in text or "d = k" in text or "d=k" in text:
                    votes["gravity"] += 1
                else:
                    votes["unit_conversion"] += 1
            elif _looks_alpha_words(sa) and _looks_alpha_words(sb):
                votes["cipher"] += 1

        if votes:
            top_cat = votes.most_common(1)[0][0]
            return top_cat

    # Fallback to text features
    if "gravity" in text or "fall" in text:                          return "gravity"
    if "bit manipulation" in text or "secret bit" in text:           return "bit_manipulation"
    if "roman" in text or "numeral" in text:                         return "numeral"
    if "cipher" in text or "encrypt" in text:                        return "cipher"
    if "equation" in text or "arithmetic" in text:                   return "equation_numeric_deduce"
    if "cryptarithm" in text:                                        return "cryptarithm_deduce"
    if "unit conversion" in text or "convert" in text:               return "unit_conversion"

    # Use gold answer format as final hint (only available at training time)
    if gold_answer:
        ga = str(gold_answer).strip()
        if _looks_binary8(ga.split("\n")[0].split()[-1]):
            return "bit_manipulation"
        if _looks_roman(ga):                                          return "numeral"
        if _looks_alpha_words(ga):                                    return "cipher"
        if _looks_float(ga):                                          return "unit_conversion"

    return "cipher"   # last resort

# Classify train set
print("Classifying train set...")
train_df["_parsed"]  = train_df["prompt"].apply(parse_prompt)
train_df["category"] = train_df.apply(
    lambda r: classify_prompt(r["prompt"], r["_parsed"], str(r["answer"])), axis=1
)
print("Train distribution:")
print(train_df["category"].value_counts().to_string())
# Sanity check — should see ALL families, not just 2
n_cats = train_df["category"].nunique()
if n_cats < 5:
    print(f"\n⚠️  Only {n_cats} categories detected — classifier may still be too aggressive.")
    print("Sample prompts that fell into 'cipher':")
    for p in train_df[train_df["category"]=="cipher"]["prompt"].head(3):
        print(f"  '{p[:120]}...'")

if test_df is not None:
    print("\nClassifying test set...")
    test_df["_parsed"]  = test_df["prompt"].apply(parse_prompt)
    # No gold_answer at test time
    test_df["category"] = test_df.apply(
        lambda r: classify_prompt(r["prompt"], r["_parsed"], None), axis=1
    )
    print(test_df["category"].value_counts().to_string())


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 8 — Deterministic solvers (extended, same as before)
# ─────────────────────────────────────────────────────────────────────────────
# %%
# (Compressed: same logic as previous notebook. Imported here from a single block
#  for portability. Full coverage: bit/numeral/unit/gravity/equation/cipher/cryptarithm)

from math import gcd as _gcd

def bit_op(b8, op, p=0):
    n = int(b8, 2)
    if   op == "ID":   r = n
    elif op == "NOT":  r = (~n) & 0xFF
    elif op == "AND":  r = n & p
    elif op == "OR":   r = n | p
    elif op == "XOR":  r = n ^ p
    elif op == "NAND": r = (~(n & p)) & 0xFF
    elif op == "NOR":  r = (~(n | p)) & 0xFF
    elif op == "XNOR": r = (~(n ^ p)) & 0xFF
    elif op == "ROL":  p %= 8; r = ((n << p) | (n >> (8 - p))) & 0xFF if p else n
    elif op == "ROR":  p %= 8; r = ((n >> p) | (n << (8 - p))) & 0xFF if p else n
    elif op == "SHL":  r = (n << p) & 0xFF
    elif op == "SHR":  r = (n >> p) & 0xFF
    elif op == "REV":  r = int(b8[::-1], 2)
    else: r = n
    return format(r, "08b")

def solve_bit(examples, question):
    pairs = []
    for a, b in examples:
        ib = re.sub(r"[^01]", "", str(a)); ob = re.sub(r"[^01]", "", str(b))
        if len(ib) == 8 and len(ob) == 8: pairs.append((ib, ob))
    if len(pairs) < 2: return None
    qb = re.sub(r"[^01]", "", str(question))
    if len(qb) != 8: return None
    for op in ["NOT", "ID", "REV"]:
        if all(bit_op(ib, op) == ob for ib, ob in pairs): return bit_op(qb, op)
    for op in ["ROL", "ROR", "SHL", "SHR"]:
        for p in range(1, 8):
            if all(bit_op(ib, op, p) == ob for ib, ob in pairs): return bit_op(qb, op, p)
    for op in ["AND", "OR", "XOR", "NAND", "NOR", "XNOR"]:
        for p in range(256):
            if all(bit_op(ib, op, p) == ob for ib, ob in pairs): return bit_op(qb, op, p)
    # Per-bit position rule (covers identity/NOT/AND/OR/XOR per output bit)
    n_ex = len(pairs)
    in_cols  = [[p[0][i] for p in pairs] for i in range(8)]
    out_cols = [[p[1][i] for p in pairs] for i in range(8)]
    rules = []
    for ob_idx in range(8):
        col = out_cols[ob_idx]; matched = None
        for i in range(8):
            if in_cols[i] == col: matched = ("ID", i); break
        if matched is None:
            for i in range(8):
                inv = ["1" if x == "0" else "0" for x in in_cols[i]]
                if inv == col: matched = ("NOT", i); break
        if matched is None:
            if all(x == "0" for x in col): matched = ("C0", None)
            elif all(x == "1" for x in col): matched = ("C1", None)
        if matched is None:
            for op_p in ["AND", "OR", "XOR"]:
                found = False
                for i in range(8):
                    for j in range(8):
                        if i == j: continue
                        pred = []
                        for e in range(n_ex):
                            a, b = in_cols[i][e], in_cols[j][e]
                            if   op_p == "AND": pred.append("1" if a=="1" and b=="1" else "0")
                            elif op_p == "OR":  pred.append("1" if a=="1" or b=="1"  else "0")
                            elif op_p == "XOR": pred.append("1" if a != b            else "0")
                        if pred == col:
                            matched = (op_p, (i, j)); found = True; break
                    if found: break
                if found: break
        if matched is None: return None
        rules.append(matched)
    out = []
    for op, arg in rules:
        if   op == "ID":  out.append(qb[arg])
        elif op == "NOT": out.append("1" if qb[arg]=="0" else "0")
        elif op == "C0":  out.append("0")
        elif op == "C1":  out.append("1")
        else:
            i, j = arg; a, b = qb[i], qb[j]
            if   op == "AND": out.append("1" if a=="1" and b=="1" else "0")
            elif op == "OR":  out.append("1" if a=="1" or b=="1"  else "0")
            elif op == "XOR": out.append("1" if a != b            else "0")
    return "".join(out)

_RV = [(1000,"M"),(900,"CM"),(500,"D"),(400,"CD"),(100,"C"),(90,"XC"),
       (50,"L"),(40,"XL"),(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]
def to_roman(n):
    s = ""
    for v, sy in _RV:
        while n >= v: s += sy; n -= v
    return s
def from_roman(s):
    vals = {'I':1,'V':5,'X':10,'L':50,'C':100,'D':500,'M':1000}
    total, prev = 0, 0
    for c in reversed(s.upper().strip()):
        v = vals.get(c, 0); total += v if v >= prev else -v; prev = v
    return total

def solve_numeral(examples, question):
    pairs = [(str(a).strip(), str(b).strip()) for a, b in examples]
    if not pairs: return None
    q = str(question).strip(); a, b = pairs[0]
    try:
        if to_roman(int(a)) == b.upper() and all(to_roman(int(x)) == y.upper() for x, y in pairs):
            return to_roman(int(q))
    except: pass
    try:
        if str(from_roman(a)) == b and all(str(from_roman(x)) == y for x, y in pairs):
            return str(from_roman(q))
    except: pass
    try:
        if bin(int(a))[2:] == b and all(bin(int(x))[2:] == y for x, y in pairs):
            return bin(int(q))[2:]
    except: pass
    try:
        if hex(int(a))[2:].upper() == b.upper() and all(hex(int(x))[2:].upper() == y.upper() for x, y in pairs):
            return hex(int(q))[2:].upper()
    except: pass
    try:
        if oct(int(a))[2:] == b and all(oct(int(x))[2:] == y for x, y in pairs):
            return oct(int(q))[2:]
    except: pass
    return None

def _fmt_u(x):
    if x == int(x): return str(int(x))
    s = f"{x:.3f}".rstrip("0").rstrip(".")
    return s if s else "0"
def solve_unit(examples, question):
    pairs = []
    for a, b in examples:
        try: pairs.append((float(str(a).strip()), float(str(b).strip())))
        except: return None
    if len(pairs) < 2: return None
    try: q = float(str(question).strip())
    except: return None
    a_vals = [y/x for x, y in pairs if x != 0]
    if a_vals and all(abs(v - a_vals[0]) < 1e-4 for v in a_vals):
        return _fmt_u(q * a_vals[0])
    xs = np.array([x for x, _ in pairs]); ys = np.array([y for _, y in pairs])
    try:
        A = np.vstack([xs, np.ones(len(xs))]).T
        ac, bc = np.linalg.lstsq(A, ys, rcond=None)[0]
        if np.allclose(ac*xs + bc, ys, atol=0.01):
            return _fmt_u(ac*q + bc)
    except: pass
    c_vals = [x*y for x, y in pairs if x != 0]
    if c_vals and all(abs(v - c_vals[0]) < 1e-4 for v in c_vals) and q != 0:
        return _fmt_u(c_vals[0]/q)
    return None

def solve_gravity(examples, question):
    ks = []
    for t, d in examples:
        try:
            tv = float(str(t).strip()); dv = float(str(d).strip())
            if tv > 0: ks.append(dv / (tv*tv))
        except: return None
    if not ks: return None
    ks.sort(); k = ks[(len(ks)-1)//2]
    try: q = float(str(question).strip())
    except: return None
    ans = k * q * q
    s = f"{ans:.10f}"
    if "." in s: i, f = s.split("."); s = i + "." + f[:3]
    return s.rstrip("0").rstrip(".") if "." in s else s

def _lcm(a, b): return abs(a*b)//_gcd(a, b) if a and b else 0
EQ_OPS = {
    "add": lambda a, b: a+b, "sub_ab": lambda a, b: a-b, "sub_ba": lambda a, b: b-a,
    "mul": lambda a, b: a*b, "div_ab": lambda a, b: a//b if b else None,
    "div_ba": lambda a, b: b//a if a else None,
    "mod_ab": lambda a, b: a%b if b else None, "mod_ba": lambda a, b: b%a if a else None,
    "abs_diff": lambda a, b: abs(a-b), "neg_abs_diff": lambda a, b: -abs(a-b),
    "max": max, "min": min, "gcd": _gcd, "lcm": _lcm,
    "power_ab": lambda a, b: a**b if 0 <= b <= 10 and a < 1000 else None,
    "power_ba": lambda a, b: b**a if 0 <= a <= 10 and b < 1000 else None,
    "concat_ab": lambda a, b: int(str(a)+str(b)),
    "concat_ba": lambda a, b: int(str(b)+str(a)),
    "digit_sum_a": lambda a, b: sum(int(d) for d in str(a)),
    "digit_sum_b": lambda a, b: sum(int(d) for d in str(b)),
    "digit_sum_all": lambda a, b: sum(int(d) for d in str(a)+str(b)),
}
def solve_equation(examples, question):
    parsed = []
    for inp, out in examples:
        m = re.fullmatch(r"^(\d+)(\D+)(\d+)$", str(inp).strip())
        if not m: return None
        a, _, b = int(m.group(1)), m.group(2), int(m.group(3))
        try: exp = int(str(out).strip())
        except: return None
        parsed.append((a, b, exp))
    qm = re.fullmatch(r"^(\d+)(\D+)(\d+)$", str(question).strip())
    if not qm: return None
    qa, _, qb = int(qm.group(1)), qm.group(2), int(qm.group(3))
    for op_name, fn in EQ_OPS.items():
        try:
            vs = [fn(a, b) for a, b, _ in parsed]
            if None in vs: continue
            if all(v == e for v, (_, _, e) in zip(vs, parsed)):
                r = fn(qa, qb)
                if r is not None: return str(r)
        except: continue
    return None

def _caesar(t, s):
    out = []
    for c in t:
        if c.isalpha():
            base = "a" if c.islower() else "A"
            out.append(chr((ord(c)-ord(base)+s) % 26 + ord(base)))
        else: out.append(c)
    return "".join(out)
def _atbash(t):
    out = []
    for c in t:
        if c.isalpha():
            base = "a" if c.islower() else "A"
            out.append(chr((25 - (ord(c)-ord(base))) % 26 + ord(base)))
        else: out.append(c)
    return "".join(out)
def solve_cipher(examples, question):
    pairs = [(str(a).lower(), str(b).lower()) for a, b in examples]
    if not pairs: return None
    q = str(question).lower()
    for s in range(1, 26):
        if all(_caesar(a, s) == b for a, b in pairs): return _caesar(q, s)
        if all(_caesar(b, s) == a for a, b in pairs): return _caesar(q, -s % 26)
    if all(_atbash(a) == b for a, b in pairs): return _atbash(q)
    c2p = {}
    for c, p in pairs:
        if len(c) != len(p): continue
        for ci, pi in zip(c, p):
            if not (ci.isalpha() and pi.isalpha()): continue
            if ci in c2p and c2p[ci] != pi: return None
            c2p[ci] = pi
    if not c2p: return None
    return "".join(c2p.get(c.lower(), c) if c.isalpha() else c for c in q)

def solve_cryptarithm(examples, question):
    pairs = []
    for a, b in examples:
        sa, sb = str(a).strip(), str(b).strip()
        if len(sa) == 5: pairs.append((sa, sb))
    if not pairs: return None
    q = str(question).strip()
    if len(q) != 5: return None
    op_map = {}
    for inp, out in pairs:
        fwd = inp[0]+inp[1]+inp[3]+inp[4]; rev = inp[3]+inp[4]+inp[0]+inp[1]
        if out == fwd: op_map[inp[2]] = "fwd"
        elif out == rev: op_map[inp[2]] = "rev"
    typ = op_map.get(q[2], "fwd")
    return q[0]+q[1]+q[3]+q[4] if typ == "fwd" else q[3]+q[4]+q[0]+q[1]

SOLVERS = {
    "bit_manipulation": solve_bit, "numeral": solve_numeral,
    "unit_conversion": solve_unit, "gravity": solve_gravity,
    "equation_numeric_deduce": solve_equation, "equation_numeric_guess": solve_equation,
    "cipher": solve_cipher,
    "cryptarithm_deduce": solve_cryptarithm, "cryptarithm_guess": solve_cryptarithm,
}

def _format_multi(test_inputs, answers):
    if len(answers) == 1: return answers[0]
    return "\n".join(f"{idx:02d} {a}" for (idx, _), a in zip(test_inputs, answers))

def solve_row(prompt, category, parsed=None):
    if parsed is None: parsed = parse_prompt(prompt)
    exs = parsed.get("examples", []); ti = parsed.get("test_inputs", [])
    if not exs or not ti: return None, "no_data"
    fn = SOLVERS.get(category)
    if fn is None:
        for ct, sv in SOLVERS.items():
            anss, ok = [], True
            for _, qv in ti:
                try: a = sv(exs, qv)
                except: a = None
                if a is None: ok = False; break
                anss.append(a)
            if ok: return _format_multi(ti, anss), f"solver:{ct}"
        return None, "no_solver"
    anss = []
    for _, qv in ti:
        try: a = fn(exs, qv)
        except: a = None
        if a is None:
            for ct, sv in SOLVERS.items():
                if ct == category: continue
                try: a = sv(exs, qv)
                except: a = None
                if a is not None: break
        if a is None: return None, f"{category}:partial_fail"
        anss.append(a)
    return _format_multi(ti, anss), f"solver:{category}"

print("✅ Solvers ready")


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 9 — Validate solvers on train set
# ─────────────────────────────────────────────────────────────────────────────
# %%
def validate_solvers(df, n=50):
    print(f"{'Category':<28} {'Acc':>7}  {'Solved':>10}")
    print("─" * 55)
    res = {}
    for cat in sorted(df["category"].unique()):
        sub = df[df["category"] == cat].head(n)
        if len(sub) == 0: continue
        correct = total = 0
        for _, row in sub.iterrows():
            gold = str(row["answer"]).strip()
            try: pred, _ = solve_row(row["prompt"], cat, row["_parsed"])
            except: pred = None
            if pred is None: pred = ""
            pn = re.sub(r"\s+", " ", str(pred).strip()).lower()
            gn = re.sub(r"\s+", " ", gold).lower()
            if pn == gn: correct += 1
            total += 1
        acc = correct / total if total else 0
        res[cat] = acc
        bar = "█" * int(acc * 20)
        print(f"{cat:<28} {acc:>6.1%}  {correct:>4}/{total:<5}  {bar}")
    return res

solver_scores = validate_solvers(train_df)


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 10 — Stage 1: solver submission
# ─────────────────────────────────────────────────────────────────────────────
# %%
def generate_solver_submission(test_df, output_path):
    results = []; unsolved = 0; cov = defaultdict(int); tot = defaultdict(int)
    for _, row in tqdm(test_df.iterrows(), total=len(test_df), desc="Stage 1"):
        cat = row["category"]; tot[cat] += 1
        try: pred, source = solve_row(row["prompt"], cat, row["_parsed"])
        except Exception as e: pred, source = None, f"err:{type(e).__name__}"
        if pred is not None: cov[cat] += 1
        else: pred = ""; unsolved += 1
        results.append({"id": row["id"], "answer": pred,
                        "_category": cat, "_source": source, "_solved": pred != ""})
    sub = pd.DataFrame(results)
    sub[["id", "answer"]].to_csv(output_path, index=False)
    print(f"\n✅ {output_path}")
    print(f"   Solved: {len(sub)-unsolved}/{len(sub)} ({100*(1-unsolved/len(sub)):.1f}%)")
    for c in sorted(tot):
        print(f"     {c:<28} {cov[c]:>4}/{tot[c]:<4}")
    return sub

if test_df is not None:
    stage1_sub = generate_solver_submission(test_df, cfg.sub_stage1_path)
    import shutil; shutil.copy(cfg.sub_stage1_path, cfg.sub_final_path)
    print(f"✅ Baseline submission ready: {cfg.sub_final_path}")


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 11 — Decide whether to run LLM stages
# ─────────────────────────────────────────────────────────────────────────────
# %%
unsolved_mask = stage1_sub["_solved"] == False
unsolved_test_df = test_df[unsolved_mask.values].copy() if test_df is not None else pd.DataFrame()
unsolved_count = len(unsolved_test_df)
elapsed_h = (time.time() - t_start) / 3600
remaining_h = 30 - elapsed_h
print(f"⏱  Elapsed: {elapsed_h:.1f}h | Remaining: {remaining_h:.1f}h | Unsolved: {unsolved_count}")
SKIP_LLM = unsolved_count == 0 or remaining_h < 6   # Need more buffer for slow Mamba fallback


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 12 — TRL-free custom data collator
# ─────────────────────────────────────────────────────────────────────────────
# %%
class CompletionOnlyCollator:
    def __init__(self, tokenizer, response_template: str, max_length: int = 2048):
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.response_token_ids = tokenizer.encode(response_template, add_special_tokens=False)
        if not self.response_token_ids:
            raise ValueError(f"Empty response template: {response_template!r}")

    def __call__(self, examples):
        texts = [ex["text"] for ex in examples]
        batch = self.tokenizer(
            texts, padding="longest", truncation=True,
            max_length=self.max_length, return_tensors="pt",
        )
        input_ids = batch["input_ids"]
        labels = input_ids.clone()
        rt = self.response_token_ids; n_resp = len(rt)
        for i in range(input_ids.size(0)):
            seq = input_ids[i].tolist()
            response_end = -1
            for j in range(len(seq) - n_resp, -1, -1):
                if seq[j:j+n_resp] == rt:
                    response_end = j + n_resp; break
            if response_end == -1: labels[i, :] = -100
            else: labels[i, :response_end] = -100
        if "attention_mask" in batch:
            labels[batch["attention_mask"] == 0] = -100
        batch["labels"] = labels
        return batch


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 13 — Three-fallback model loader (handles cutlass-missing case)
# ─────────────────────────────────────────────────────────────────────────────
# %%
def load_nemotron_model(model_path: str):
    """
    Try in order:
      1. NVIDIA Utility Script's load function (if any)
      2. transformers with use_mamba_kernels=False
      3. transformers with mamba_ssm stubbed out
    """
    from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig

    print(f"Loading tokenizer from {model_path}...")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path, trust_remote_code=True, use_fast=True, local_files_only=True,
    )
    if tokenizer.pad_token is None: tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    # ── Attempt 1: Utility-script-provided loader ──────────────────────────
    for script_path in (util_scripts or []):
        try:
            mod_name = os.path.splitext(os.path.basename(script_path))[0]
            mod = importlib.import_module(mod_name)
            for fn_name in ["load_model", "get_model", "build_model"]:
                if hasattr(mod, fn_name):
                    print(f"Trying utility script: {mod_name}.{fn_name}()")
                    model = getattr(mod, fn_name)(model_path)
                    print("✅ Loaded via utility script")
                    return model, tokenizer
        except Exception as e:
            print(f"  utility script attempt failed: {type(e).__name__}: {str(e)[:100]}")

    # ── Attempt 2: use_mamba_kernels=False ─────────────────────────────────
    try:
        print("Trying: load with use_mamba_kernels=False...")
        config = AutoConfig.from_pretrained(model_path, trust_remote_code=True, local_files_only=True)
        # Try several flag names commonly used in Nemotron-H variants
        for flag in ["use_mamba_kernels", "use_fast_kernels", "use_kernels"]:
            if hasattr(config, flag):
                setattr(config, flag, False)
                print(f"  set config.{flag} = False")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            config            = config,
            torch_dtype       = torch.bfloat16,
            device_map        = "auto",
            trust_remote_code = True,
            local_files_only  = True,
            use_mamba_kernels = False,   # passed through as kwarg to model __init__
        )
        print("✅ Loaded with mamba kernels disabled (slow path)")
        return model, tokenizer
    except TypeError as e:
        # use_mamba_kernels not accepted as kwarg
        print(f"  kwarg not accepted: {e}")
    except ImportError as e:
        print(f"  still hits import: {e}")
    except Exception as e:
        print(f"  attempt 2 failed: {type(e).__name__}: {str(e)[:150]}")

    # ── Attempt 3: Stub out mamba_ssm modules before import ────────────────
    print("Trying: stub mamba_ssm to force PyTorch fallback...")
    import types
    # Pre-create empty modules in sys.modules so `import mamba_ssm` succeeds
    # but raises AttributeError on any attribute access. The model's modeling
    # file should detect the missing kernels and use the pure-PyTorch path.
    for mod_name in ["mamba_ssm", "mamba_ssm.ops", "mamba_ssm.ops.triton",
                     "mamba_ssm.ops.triton.ssd_combined", "causal_conv1d",
                     "cutlass"]:
        if mod_name not in sys.modules:
            stub = types.ModuleType(mod_name)
            stub.__path__ = []
            sys.modules[mod_name] = stub

    try:
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype       = torch.bfloat16,
            device_map        = "auto",
            trust_remote_code = True,
            local_files_only  = True,
        )
        print("✅ Loaded with stubbed kernels (slowest fallback)")
        return model, tokenizer
    except Exception as e:
        print(f"\n❌ All loading paths failed.")
        print(f"   Last error: {type(e).__name__}: {e}")
        print("\nNext steps:")
        print("  1. Inspect the NVIDIA Utility Script (cell 2 output) for a load function.")
        print("  2. Try adding a Kaggle Dataset with cutlass + mamba_ssm wheels.")
        print("  3. Skip LLM stage: the solver-only submission is already saved.")
        raise


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 14 — Stage 2: Fine-tune (only if model loads)
# ─────────────────────────────────────────────────────────────────────────────
# %%
if not SKIP_LLM:
    try:
        model, tokenizer = load_nemotron_model(MODEL_PATH)
        MODEL_LOADED = True
    except Exception as e:
        print(f"⚠️  Model loading failed: {e}")
        print("Sticking with Stage 1 (solver-only) submission.")
        MODEL_LOADED = False

    if MODEL_LOADED:
        from transformers import TrainingArguments, Trainer
        from peft import LoraConfig, get_peft_model, TaskType
        from datasets import Dataset

        RESPONSE_TEMPLATE = "\n### Answer:\n"
        rows = []
        for _, row in train_df.iterrows():
            rows.append({
                "text": f"{row['prompt']}{RESPONSE_TEMPLATE}{row['answer']}",
                "category": row["category"],
            })
        # Stratified sample
        by_cat = defaultdict(list)
        for r in rows: by_cat[r["category"]].append(r)
        sampled = []
        for cat, lst in by_cat.items():
            n = min(400, len(lst))
            sampled.extend(random.sample(lst, n))
        random.shuffle(sampled)
        print(f"Training corpus: {len(sampled)} examples")
        print(Counter(r["category"] for r in sampled))

        corpus_ds = Dataset.from_list([{"text": r["text"]} for r in sampled])

        model.config.use_cache = False
        try:
            model.gradient_checkpointing_enable()
            model.enable_input_require_grads()
        except Exception as e:
            print(f"  gradient_checkpointing not available: {e}")

        lora_cfg = LoraConfig(
            r              = cfg.lora_r,
            lora_alpha     = cfg.lora_alpha,
            lora_dropout   = cfg.lora_dropout,
            target_modules = ["q_proj","k_proj","v_proj","o_proj"],  # attention-only for hybrid
            bias           = "none",
            task_type      = TaskType.CAUSAL_LM,
        )
        model = get_peft_model(model, lora_cfg)
        model.print_trainable_parameters()

        targs = TrainingArguments(
            output_dir                  = str(cfg.adapter_dir),
            num_train_epochs            = cfg.num_train_epochs,
            per_device_train_batch_size = cfg.per_device_train_batch_size,
            gradient_accumulation_steps = cfg.gradient_accumulation_steps,
            gradient_checkpointing      = True,
            optim                       = "adamw_torch_fused",
            logging_steps               = 10,
            save_strategy               = "no",
            learning_rate               = cfg.learning_rate,
            weight_decay                = 0.001,
            bf16                        = True,
            max_grad_norm               = 0.3,
            warmup_ratio                = cfg.warmup_ratio,
            lr_scheduler_type           = "cosine",
            report_to                   = "none",
            remove_unused_columns       = False,
        )
        collator = CompletionOnlyCollator(
            tokenizer=tokenizer, response_template=RESPONSE_TEMPLATE,
            max_length=cfg.max_seq_length,
        )
        trainer = Trainer(
            model=model, args=targs, train_dataset=corpus_ds,
            data_collator=collator, tokenizer=tokenizer,
        )
        stage2_t0 = time.time()
        try:
            trainer.train()
            trainer.model.save_pretrained(str(cfg.adapter_dir))
            print(f"⏱  Stage 2: {(time.time()-stage2_t0)/60:.1f} min")
        except Exception as e:
            print(f"⚠️  Training failed: {e}")
            print("Submission falls back to Stage 1 (solvers only)")
            MODEL_LOADED = False
        del trainer; gc.collect(); torch.cuda.empty_cache()


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 15 — Stage 3: LLM inference on unsolved rows (if model loaded)
# ─────────────────────────────────────────────────────────────────────────────
# %%
def _extract_answer(text):
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    if m: return m.group(1).strip()
    m = re.search(r"###\s*Answer\s*:?\s*\n(.+?)(?:\n###|\Z)", text, re.DOTALL)
    if m: return m.group(1).strip()
    m = re.search(r"(?:^|\n)Answer\s*:\s*(.+?)(?:\n|$)", text)
    if m: return m.group(1).strip()
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    return lines[-1] if lines else ""

if not SKIP_LLM and 'MODEL_LOADED' in dir() and MODEL_LOADED and unsolved_count > 0:
    model.eval()
    llm_ans = {}
    budget_s = cfg.stage3_max_hours * 3600
    t0 = time.time()
    for i, (_, row) in enumerate(tqdm(unsolved_test_df.iterrows(),
                                       total=len(unsolved_test_df), desc="Stage 3")):
        if time.time() - t0 > budget_s:
            print(f"⏰ Budget exhausted at {i}/{len(unsolved_test_df)}")
            break
        full = f"{row['prompt']}\n### Answer:\n"
        inputs = tokenizer(full, return_tensors="pt", truncation=True,
                           max_length=cfg.max_seq_length).to(DEVICE)
        cands = []
        try:
            with torch.no_grad():
                for _ in range(cfg.num_votes):
                    out = model.generate(
                        **inputs,
                        max_new_tokens=cfg.max_new_tokens,
                        do_sample=cfg.num_votes > 1,
                        temperature=cfg.temperature if cfg.num_votes > 1 else 1.0,
                        top_p=cfg.top_p,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    gen = tokenizer.decode(
                        out[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                    )
                    cands.append(_extract_answer(gen))
            llm_ans[row["id"]] = Counter(cands).most_common(1)[0][0] if cands else ""
        except Exception as e:
            print(f"  row {row['id']}: {e}")
            llm_ans[row["id"]] = ""
        if (i+1) % 50 == 0:
            out = stage1_sub.copy()
            for rid, a in llm_ans.items():
                out.loc[out["id"]==rid, "answer"] = a
            out[["id","answer"]].to_csv(cfg.sub_final_path, index=False)
    # Final write
    out = stage1_sub.copy()
    for rid, a in llm_ans.items():
        out.loc[out["id"]==rid, "answer"] = a
    out[["id","answer"]].to_csv(cfg.sub_final_path, index=False)
    print(f"⏱  Stage 3: {(time.time()-t0)/3600:.2f}h")


# ─────────────────────────────────────────────────────────────────────────────
#  CELL 16 — Verify final submission
# ─────────────────────────────────────────────────────────────────────────────
# %%
if cfg.sub_final_path.exists():
    final = pd.read_csv(cfg.sub_final_path)
    print(f"submission.csv : {len(final)} rows")
    print(f"empty answers  : {(final['answer'].fillna('')=='').sum()}")
    missing = set(test_df["id"]) - set(final["id"]) if test_df is not None else set()
    print(f"missing ids    : {len(missing)}")
    print(f"\nSample:\n{final.head(10).to_string()}")
print(f"\n⏱  Total: {(time.time()-t_start)/3600:.2f}h")