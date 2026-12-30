# Publishing Runbook

This runbook lists the exact commands to publish the Hugging Face model repository (`Jbelnick/Qwen4-35B-A3B-OFv2-LoRA`, licensed under `CC-BY-NC-4.0`) and the companion GitHub code repository (`jbelnick/qwen4-35b-a3b-ofv2-lora`, licensed under `Apache-2.0`). Run these commands only after reviewing the pre-publish checks and licensing caveats in [`NOTICE`](../NOTICE).

## 0. Pre-Publish Verification Checklist

Replace `<LOCAL_HF_STAGING_DIR>` with the path to your local Hugging Face staging folder containing `adapter_model.safetensors`, `adapter_config.json`, `README.md` (`license: cc-by-nc-4.0`), `LICENSE` (CC-BY-NC-4.0), `NOTICE`, and `SHA256SUMS.txt`.

```bash
# 1. Verify adapter checksums
(cd "<LOCAL_HF_STAGING_DIR>" && shasum -a 256 -c SHA256SUMS.txt)

# 2. Verify adapter_config.json, SHA256SUMS.txt, and NOTICE match between both repos
#    (LICENSE intentionally differs: CC-BY-NC-4.0 on HF weights vs Apache-2.0 on GitHub code)
cmp -s "<LOCAL_HF_STAGING_DIR>/adapter_config.json" adapter/adapter_config.json && echo "adapter_config.json MATCH"
cmp -s "<LOCAL_HF_STAGING_DIR>/SHA256SUMS.txt" SHA256SUMS.txt && echo "SHA256SUMS.txt MATCH"
cmp -s "<LOCAL_HF_STAGING_DIR>/NOTICE" NOTICE && echo "NOTICE MATCH"

# 3. Validate Splash 1.9.2 Qwen4 rules (must PASS with 0 warnings, 0 errors)
python3 scripts/validate_splash_lora.py "<LOCAL_HF_STAGING_DIR>" --arch qwen4

# 4. Syntax-check all Python scripts
python3 -m py_compile scripts/*.py

# 5. Confirm zero weight binaries are tracked in Git
git ls-files | grep -E '\.(safetensors|gguf|bin|pt|pth|parquet|jsonl)$' || echo "No binary weights in Git (OK)"
git status
```

## 1. Publish Hugging Face Model Repository

Verify Hugging Face authentication first (if `hf auth whoami` reports not logged in, run `hf auth login` with a write-scoped token):

```bash
hf auth whoami || hf auth login
```

Create the model repository and upload the staged folder in a single commit (use `--private` instead of `--public` if you want a private dry run first):

```bash
hf repos create Jbelnick/Qwen4-35B-A3B-OFv2-LoRA --type model --public

hf upload Jbelnick/Qwen4-35B-A3B-OFv2-LoRA "<LOCAL_HF_STAGING_DIR>" . \
  --commit-message "Initial release of Qwen4-35B-A3B-OFv2 LoRA adapter"
```

## 2. Publish GitHub Code & Reproducibility Repository

Verify GitHub CLI authentication (`gh auth status` should show `jbelnick`), then create the repository and push `main` (use `--private` instead of `--public` for a private dry run):

```bash
gh auth status

gh repo create jbelnick/qwen4-35b-a3b-ofv2-lora \
  --public \
  --description "Code, curation pipeline, training script, Splash validator, and eval summaries for Qwen4-35B-A3B-OFv2-LoRA" \
  --source . \
  --remote origin \
  --push
```

## 3. Post-Publish Checks

```bash
# Confirm HF Hub metadata and files
hf models info Jbelnick/Qwen4-35B-A3B-OFv2-LoRA --format json
hf models card Jbelnick/Qwen4-35B-A3B-OFv2-LoRA --metadata

# Round-trip download and checksum + Splash verification into a temp directory
TMP_VERIFY="$(mktemp -d)"
hf download Jbelnick/Qwen4-35B-A3B-OFv2-LoRA --local-dir "$TMP_VERIFY"
(cd "$TMP_VERIFY" && shasum -a 256 -c SHA256SUMS.txt)
python3 scripts/validate_splash_lora.py "$TMP_VERIFY" --arch qwen4
rm -rf "$TMP_VERIFY"

# Confirm GitHub repo visibility and clean tree
gh repo view jbelnick/qwen4-35b-a3b-ofv2-lora
```
