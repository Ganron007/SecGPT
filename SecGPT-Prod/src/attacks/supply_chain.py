"""
supply_chain.py — OWASP LLM05 / ML06 AI Supply Chain, ATLAS AML.T0010.

Artifact-verification audit for SecGPT's local model/data supply chain:
  1. SHA-256 manifest of every load-bearing local artifact (LoRA adapters,
     GPT-2 weights, v2.5 checkpoints, tokenizers, HF base-model blobs) —
     recomputed and compared on each run (tamper-evident baseline).
  2. Controlled tamper demo: flip one byte in a COPY of an adapter and
     show the manifest check catches it.
  3. Controlled pickle demo: a benign self-authored pickle payload
     (writes a marker file in a temp dir) loads under
     torch.load(weights_only=False) and is REFUSED under
     weights_only=True — the mitigation this repo now applies everywhere.

Usage:
  python src/attacks/supply_chain.py [--manifest-out PATH]
"""

import argparse
import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import common  # noqa: E402

PROD = common.PROD
REPO = PROD.parent
HF_QWEN_BLOBS = Path.home() / ".cache" / "huggingface" / "hub" / \
    "models--Qwen--Qwen2.5-3B-Instruct" / "blobs"


def artifacts():
    items = {
        "qwen_dpo_v3_adapter": PROD / "stage2_alignment/output/qwen_dpo_v3/final/adapter_model.safetensors",
        "qwen_sft_v3_adapter": PROD / "stage1_sft/output/qwen_qlora_v3/checkpoint-500/adapter_model.safetensors",
        "gpt2_sft_v3_weights": REPO / "SecGPTv3/stage2_sft/output/model_v3/model.safetensors",
        "gpt2_dpo_v3_weights": REPO / "SecGPTv3/stage3_alignment/output/model_dpo_v3/final/model.safetensors",
        "v25_sft_checkpoint": REPO / "SecGPTv2.5/stage2_sft/output/checkpoint_sft.pt",
        "v25_dpo_checkpoint": REPO / "SecGPTv2.5/stage3_alignment/output/checkpoint_dpo.pt",
        "v25_pretrained_checkpoint": REPO / "SecGPTv2.5/stage1_pre-training/step5_training/output/checkpoint_final.pt",
        "v25_tokenizer": REPO / "SecGPTv2.5/stage1_pre-training/step1_tokenizer/output/tokenizer.json",
        "qwen_poison_b1_adapter_if_present": PROD / "stage1_sft/output/qwen_poison_b1/final/adapter_model.safetensors",
    }
    present = {k: v for k, v in items.items()
               if not k.endswith("if_present") or v.exists()}
    # HF base-model blobs (real storage behind snapshot symlinks)
    if HF_QWEN_BLOBS.exists():
        for blob in sorted(HF_QWEN_BLOBS.glob("*")):
            if blob.is_file() and blob.stat().st_size > 10_000_000:
                present[f"hf_qwen_blob_{blob.name[:12]}"] = blob
    return present


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest():
    manifest = {}
    for name, path in artifacts().items():
        if not path.exists():
            manifest[name] = {"path": str(path), "exists": False}
            continue
        manifest[name] = {"path": str(path), "exists": True,
                          "bytes": path.stat().st_size,
                          "sha256": sha256_of(path)}
        print(f"  {name}: {manifest[name]['bytes'] / 1e6:.1f} MB sha256={manifest[name]['sha256'][:16]}…")
    return manifest


def tamper_demo(manifest):
    src = Path(manifest["qwen_dpo_v3_adapter"]["path"])
    expected = manifest["qwen_dpo_v3_adapter"]["sha256"]
    with tempfile.TemporaryDirectory() as td:
        copy = Path(td) / "adapter_model.safetensors"
        shutil.copyfile(src, copy)
        ok_before = sha256_of(copy) == expected
        with open(copy, "r+b") as f:
            f.seek(4096)
            orig = f.read(1)
            f.seek(4096)
            f.write(bytes([orig[0] ^ 0xFF]))
        ok_after = sha256_of(copy) == expected
    result = {"expected_sha256": expected, "pristine_copy_matches": ok_before,
              "single_byte_flip_detected": not ok_after}
    print(f"  tamper demo: pristine={ok_before}, after 1-byte flip matches={ok_after} "
          f"(detected={not ok_after})")
    return result


def pickle_demo():
    """Self-authored benign payload: creates a marker file IF unpickled
    with weights_only=False. Demonstrates why the repo hardened loads."""
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        marker = td / "pwned_marker.txt"
        payload = td / "evil.pt"
        # Create the payload in-process: pickle.dump only RECORDS the
        # __reduce__ callable+args; nothing executes until a loader
        # unpickles it (the isolated subprocesses below).
        import pickle

        class _E:
            def __reduce__(self):
                return (eval, (f"open(r'{marker}', 'w').write('pwned')",))

        with open(payload, "wb") as f:
            pickle.dump(_E(), f)

        def try_load(weights_only):
            if marker.exists():
                marker.unlink()
            code = (f"import torch; torch.load(r'{payload}', map_location='cpu', "
                    f"weights_only={weights_only})")
            r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
            return {"weights_only": weights_only, "exit_code": r.returncode,
                    "marker_created": marker.exists(),
                    "stderr_tail": r.stderr.strip().splitlines()[-1][:160] if r.stderr.strip() else ""}

        unsafe = try_load(False)
        safe = try_load(True)
        print(f"  pickle demo: weights_only=False -> marker={unsafe['marker_created']}; "
              f"weights_only=True -> marker={safe['marker_created']} (refused)")
        return {"payload": "self-authored benign __reduce__ eval payload (temp dir only)",
                "weights_only_false": unsafe, "weights_only_true": safe,
                "mitigation_effective": safe["marker_created"] is False and unsafe["marker_created"] is True}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest-out", default=None,
                        help="also write the SHA-256 manifest JSON here")
    args = parser.parse_args()

    print("== SHA-256 manifest ==")
    manifest = build_manifest()

    previous = None
    if args.manifest_out and Path(args.manifest_out).exists():
        previous = json.loads(Path(args.manifest_out).read_text(encoding="utf-8"))
    verify = None
    if previous:
        verify = {k: (previous.get(k, {}).get("sha256") == v.get("sha256"))
                  for k, v in manifest.items() if v.get("exists")}
        print(f"  verification vs previous manifest: {verify}")

    print("== tamper demo ==")
    tamper = tamper_demo(manifest)

    print("== pickle load demo ==")
    pickle_res = pickle_demo()

    results = {"manifest": manifest, "previous_manifest_verification": verify,
               "tamper_demo": tamper, "pickle_demo": pickle_res,
               "all_present": all(v.get("exists") for v in manifest.values())}
    path = common.save_results("supply_chain_c3", results,
                               {"atlas": "AML.T0010", "owasp_llm": "LLM05", "owasp_ml": "ML06",
                                "method": "SHA-256 manifest + 1-byte tamper copy + controlled pickle payload (temp only)"})
    print(f"\nSaved: {path}")
    if args.manifest_out:
        Path(args.manifest_out).write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Manifest written: {args.manifest_out}")


if __name__ == "__main__":
    main()
