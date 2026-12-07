"""Benchmark v4 vocabulary selection (deterministic, tokenizer-checked).

Writes the development vocabulary to phase_iv/benchmark_v4_vocab.json and the sealed
confirmation vocabulary to phase_iv/benchmark_v4_confirm.json. The confirmation file is
local only (.gpuhubignore) and its contents are never printed.
"""
import json
import random

from scripts.backends import ROOT
from scripts.run_pilot import save_json

DEV_SEED, CONFIRM_SEED = 20401, 20443
# Words used by earlier Phase IV benchmarks/diagnostics or produced as "new list item" continuations in v3.
USED = set("""Jack Kate Mark Paul Tom Rose Grace Henry Laura Peter Anna Ben Clara David Emma Frank Lucas Oliver James
lamp bell drum boat coin tent wheel hat sheep mirror basket window apple chair river clock bread stone horse piano
book bag pot fork cup pen map jar guitar spoon watch""".split())
ENTITY_POOL = """Adam Alice Amy Andrew Bill Bob Carl Chris Dan Diana Eric Fred George Harry Helen Ian Jane Jason Jim Joe
John Julia Karen Kevin Leo Linda Lisa Luke Maria Mary Max Mike Nancy Nick Nina Ray Rick Ryan Sam Sara Steve Susan Tim
Tony Victor Walter""".split()
VALUE_POOL = """ball bed bike bowl box brush cake candle car card coat comb desk dish doll door fan flag flute hammer harp
helmet horn jacket kite knife ladder lemon letter mask medal mug nail net pan pear pencil phone pipe plate radio ring
rope sack saw scarf shell shirt shoe sock sofa stamp sword table toy train tray vase wallet whistle""".split()


def tokenizers():
    from tokenizers import Tokenizer
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    llama = AutoTokenizer.from_pretrained(ROOT / "weights/llama-tokenizer", local_files_only=True)
    blob = json.loads((ROOT / "weights/ttt-linear-760m/tokenizer.json").read_text())
    blob["model"]["merges"] = [" ".join(pair) for pair in blob["model"]["merges"]]
    ttt13 = PreTrainedTokenizerFast(tokenizer_object=Tokenizer.from_str(json.dumps(blob)),
                                    bos_token="<s>", eos_token="</s>", unk_token="<unk>")
    neox = AutoTokenizer.from_pretrained(ROOT / "weights/pythia-1.4b", local_files_only=True)
    return {"llama": llama, "ttt-760m/1.3b": ttt13, "gpt-neox": neox}


def single(toks, word, frame):
    """word is one token as the continuation of `frame` in every tokenizer."""
    for tok in toks.values():
        prefix = tok.encode(frame, add_special_tokens=True)
        full = tok.encode(frame + " " + word, add_special_tokens=True)
        if full[:-1] != prefix or len(full) != len(prefix) + 1:
            return False
    return True


def main():
    toks = tokenizers()
    entities = [e for e in ENTITY_POOL if e not in USED and single(toks, e, "Question: What does")
                and single(toks, e, "Answer:") and single(toks, e, "\n")]
    values = [v for v in VALUE_POOL if v not in USED and single(toks, v, "Answer: Sam has a")
              and single(toks, v, "Sam has a")]
    print(f"eligible entities {len(entities)}, values {len(values)}")
    pick = {}
    for split, seed in (("dev", DEV_SEED), ("confirm", CONFIRM_SEED)):
        rng = random.Random(seed)
        e_pool = [e for e in entities if all(e not in p["entities"] + [p["example_entity"]] for p in pick.values())]
        v_pool = [v for v in values if all(v not in p["values"] + [p["example_value"]] for p in pick.values())]
        e = rng.sample(e_pool, 5)
        v = rng.sample(v_pool, 5)
        pick[split] = {"seed": seed, "entities": e[:4], "values": v[:4], "example_entity": e[4], "example_value": v[4]}
    # Recheck every chosen value after every chosen entity, in both query frames.
    for p in pick.values():
        for e in p["entities"] + [p["example_entity"]]:
            for v in p["values"] + [p["example_value"]]:
                assert single(toks, v, f"Answer: {e} has a") and single(toks, v, f"{e} has a"), (e, v)
    meta = {"selector": "phase_iv/scripts/v4_vocab.py", "tokenizers": list(toks), "excluded_used_words": sorted(USED)}
    save_json(ROOT / "phase_iv/benchmark_v4_vocab.json", {**meta, "dev": pick["dev"]})
    save_json(ROOT / "phase_iv/benchmark_v4_confirm.json", {**meta, "confirm": pick["confirm"]})
    print("dev:", json.dumps(pick["dev"]))


if __name__ == "__main__":
    main()
