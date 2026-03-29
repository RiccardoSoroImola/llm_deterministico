import argparse
import sys
import os
import random
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

SEED = 42

# Fix: ensure rotary cos/sin are on same device as position_ids for Mistral
try:
    from transformers.models.mistral import modeling_mistral as _mm
    _orig_apply_rotary = getattr(_mm, "apply_rotary_pos_emb", None)

    def _safe_apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids=None, *args, **kwargs):
        try:
            if position_ids is not None and hasattr(position_ids, "device"):
                cos = cos.to(position_ids.device)
                sin = sin.to(position_ids.device)
        except Exception:
            pass
        if _orig_apply_rotary is not None:
            return _orig_apply_rotary(query_states, key_states, cos, sin, position_ids, *args, **kwargs)
        return query_states, key_states

    if _orig_apply_rotary is not None:
        _mm.apply_rotary_pos_emb = _safe_apply_rotary_pos_emb
except Exception:
    pass


def generate_number_runs(model, tokenizer, prompt: str, runs: int, max_new_tokens: int, seed: int):
    # ensure seeds
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    results = []
    device = next(model.parameters()).device
    for i in range(runs):
        encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
        # move tensors
        for k, v in encoded.items():
            if isinstance(v, torch.Tensor):
                encoded[k] = v.to(device)
        with torch.no_grad():
            out = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0)
        input_len = encoded["input_ids"].shape[-1]
        new_tokens = out[0][input_len:]
        results.append(tokenizer.decode(new_tokens, skip_special_tokens=True).strip())
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="mistralai/Mistral-7B-Instruct-v0.2")
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--max-new-tokens", type=int, default=6)
    """
    main.py
    --------------
    Minimal runner to load a 4-bit quantized causal model (Mistral 7B instruct example)
    and ask it to produce a single integer per prompt run. The script is intentionally
    small and focuses on clarity for publishing in a public repository.

    Notes:
    - This repository targets a GPU + CUDA environment on Windows (or WSL2/Linux).
    - `torch` should be installed separately with the CUDA-enabled wheel matching
      your system (see README.md).

    Usage example:
      python main.py --model-id mistralai/Mistral-7B-Instruct-v0.2 --runs 20

    The script writes `output.txt` (raw model outputs) and `numbers.txt` (one
    integer per run if one is found).
    """

    from typing import List
    import argparse
    import sys
    import os
    import random
    import re

    import numpy as np
    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

    SEED = 42


    # Some Mistral implementations keep rotary cos/sin buffers on CPU which
    # can cause device-mismatch indexing errors. This small, defensive
    # monkeypatch moves cos/sin to the same device as position_ids when
    # present. It is non-invasive and wrapped in try/except to remain safe
    # if the internal API changes.
    try:
        from transformers.models.mistral import modeling_mistral as _mm
        _orig_apply_rotary = getattr(_mm, "apply_rotary_pos_emb", None)

        def _safe_apply_rotary_pos_emb(query_states, key_states, cos, sin, position_ids=None, *args, **kwargs):
            try:
                if position_ids is not None and hasattr(position_ids, "device"):
                    cos = cos.to(position_ids.device)
                    sin = sin.to(position_ids.device)
            except Exception:
                pass
            if _orig_apply_rotary is not None:
                return _orig_apply_rotary(query_states, key_states, cos, sin, position_ids, *args, **kwargs)
            return query_states, key_states

        if _orig_apply_rotary is not None:
            _mm.apply_rotary_pos_emb = _safe_apply_rotary_pos_emb
    except Exception:
        # If anything goes wrong, fall back to default behavior.
        pass


    def generate_number_runs(model, tokenizer, prompt: str, runs: int, max_new_tokens: int, seed: int) -> List[str]:
        """Run the same prompt `runs` times and return the model's generated text for each run.

        Determinism: we set Python/NumPy/torch seeds here. The generation uses
        greedy decoding (`do_sample=False`) so results are deterministic given
        identical environment, model weights and torch/CUDA setup.
        """
        # set seeds for reproducibility
        os.environ.setdefault("PYTHONHASHSEED", str(seed))
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        results: List[str] = []
        # determine device where model lives (works for sharded and non-sharded models)
        device = next(model.parameters()).device

        for _ in range(runs):
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=True)
            # move all tensors to model device to avoid device mismatch errors
            for k, v in encoded.items():
                if isinstance(v, torch.Tensor):
                    encoded[k] = v.to(device)
            with torch.no_grad():
                out = model.generate(**encoded, max_new_tokens=max_new_tokens, do_sample=False, repetition_penalty=1.0)
            input_len = encoded["input_ids"].shape[-1]
            new_tokens = out[0][input_len:]
            text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            results.append(text)
        return results


    def main() -> None:
        parser = argparse.ArgumentParser(description="Minimal deterministic number-generator using a 4-bit model.")
        parser.add_argument("--model-id", default="mistralai/Mistral-7B-Instruct-v0.2")
        parser.add_argument("--runs", type=int, default=20)
        parser.add_argument("--max-new-tokens", type=int, default=6)
        parser.add_argument("--seed", type=int, default=SEED)
        args = parser.parse_args()

        # Set deterministic options where possible. Note that full determinism
        # across different CUDA/toolkit/driver versions is not guaranteed.
        os.environ.setdefault("PYTHONHASHSEED", str(args.seed))
        random.seed(args.seed)
        np.random.seed(args.seed)
        try:
            torch.use_deterministic_algorithms(True)
        except Exception:
            pass
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

        if not torch.cuda.is_available():
            print("CUDA non disponibile. Serve GPU per caricare il modello in 4-bit.")
            sys.exit(1)

        print("Caricamento tokenizer...")
        tokenizer = AutoTokenizer.from_pretrained(args.model_id)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # BitsAndBytes config for 4-bit NF4 quantization. Adjust compute dtype
        # if you prefer fp32 on CPU or different trade-offs.
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )

        print("Caricamento modello 4-bit... (potrebbe richiedere alcuni minuti)")
        # small safe wrapper: bitsandbytes 4-bit models sometimes raise in
        # PreTrainedModel.to — we catch that and continue (returns self).
        try:
            from transformers.modeling_utils import PreTrainedModel
            _orig_to = PreTrainedModel.to

            def _safe_to(self, *a, **kw):
                try:
                    return _orig_to(self, *a, **kw)
                except ValueError as e:
                    msg = str(e).lower()
                    if "4-bit" in msg or "8-bit" in msg or "bitsandbytes" in msg:
                        return self
                    raise

            PreTrainedModel.to = _safe_to
        except Exception:
            _orig_to = None

        model = AutoModelForCausalLM.from_pretrained(
            args.model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.float16,
            low_cpu_mem_usage=True,
        )

        # restore original .to if we patched it
        try:
            if _orig_to is not None:
                from transformers.modeling_utils import PreTrainedModel
                PreTrainedModel.to = _orig_to
        except Exception:
            pass

        model.eval()

        PROMPT = (
            "Esempio:\nUser: Genera UN SOLO numero intero casuale tra 1 e 100.\nAssistant: 42\n\n"
            "User: Genera UN SOLO numero intero casuale tra 1 e 100.\nAssistant:"
        )

        results = generate_number_runs(model, tokenizer, PROMPT, args.runs, args.max_new_tokens, args.seed)

        # save outputs and extract numbers
        with open("output.txt", "w", encoding="utf-8") as fh:
            fh.write(f"Prompt: {PROMPT}\n\n")
            for i, r in enumerate(results, start=1):
                fh.write(f"Run {i}: {r}\n")

        nums = []
        for r in results:
            m = re.search(r"(-?\\d+)", r)
            nums.append(m.group(1) if m else "")
        with open("numbers.txt", "w", encoding="utf-8") as fh:
            fh.write("\n".join(nums))

        print(f"Done. Wrote output.txt and numbers.txt (runs={args.runs}).")


    if __name__ == "__main__":
        main()
