# RelationPrompt — Zero-Shot Relation Classification (ZeroRC)

This repository adapts [`declare-lab/RelationPrompt`](https://github.com/declare-lab/RelationPrompt) (ACL Findings 2022) to reproduce **Zero-Shot Relation Classification (ZeroRC)** on **Wiki-ZSL** and **FewRel** ($m \in \{5, 10, 15\}$, averaged over 5 seeds `0..4`, evaluated by **Macro P / R / F1** — Table 4 of RelationPrompt / Table 3 of G-NSR), with compatibility updates for Python 3.10–3.12, PyTorch 2.x (CUDA 12), `transformers` 4.36–4.57, and Pydantic v1/v2.

---

## 1. Installation

Create a virtual environment, install PyTorch matching your CUDA driver (e.g., `cu124` or `cu128` for CUDA 12.x drivers), and install the dependencies from `requirements.txt`:

```bash
python3 -m venv .venv_rp
source .venv_rp/bin/activate

pip install --upgrade pip
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Verify GPU availability and package consistency:

```bash
pip check
python -c "import torch, wrapper; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
```

---

## 2. Download Datasets & Models

### Datasets (`zero_rte_data.zip`)
Download and extract the benchmark splits (Wiki-ZSL & FewRel for $m \in \{5, 10, 15\}$, seeds `0..4`):

```bash
wget https://github.com/declare-lab/RelationPrompt/releases/download/v1.0.0/zero_rte_data.zip
unzip zero_rte_data.zip
```

Extracted splits are placed at:
`outputs/data/splits/zero_rte/{fewrel,wiki}/unseen_{5,10,15}_seed_{0..4}/{train,dev,test}.jsonl`

### Base Models (`gpt2` & `facebook/bart-base`)
`gpt2` and `facebook/bart-base` are downloaded automatically from HuggingFace Hub during training. To pre-download them beforehand:

```bash
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
for m, cls in [('gpt2', AutoModelForCausalLM), ('facebook/bart-base', AutoModelForSeq2SeqLM)]:
    AutoTokenizer.from_pretrained(m)
    cls.from_pretrained(m)
"
```

*(Optional)* Pretrained checkpoints for `unseen_10_seed_0` from the original release can be downloaded to test ZeroRC evaluation directly without training:

```bash
wget https://github.com/declare-lab/RelationPrompt/releases/download/v1.0.0/model_fewrel_unseen_10_seed_0.tar
wget https://github.com/declare-lab/RelationPrompt/releases/download/v1.0.0/model_wiki_unseen_10_seed_0.tar
tar -xf model_fewrel_unseen_10_seed_0.tar
tar -xf model_wiki_unseen_10_seed_0.tar
```

---

## 3. Training

The RelationPrompt training pipeline trains a GPT-2 `Generator` and a BART-base `Extractor` on seen relations, generates synthetic samples (`250` per unseen relation), and fine-tunes `extractor_final` on the synthetic data.

> **Important notes:**
> - Always pin a **single GPU** (`CUDA_VISIBLE_DEVICES=<id>`) so the effective batch size stays `64 × 2 = 128` as in the paper (avoiding multi-GPU `DataParallel` changing effective batch size).
> - For GPUs with 12–16 GB VRAM, pass `--batch_size 32 --grad_accumulation 4` to keep effective batch size `128`.
> - If `HF_HOME` is on a network/NAS filesystem, set `HF_DATASETS_CACHE=/tmp/hf_datasets_cache_$USER` to avoid file-locking hangs in `datasets`.

### Train a single fold
```bash
CUDA_VISIBLE_DEVICES=0 python wrapper.py main \
  --path_train outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/train.jsonl \
  --path_dev outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/dev.jsonl \
  --path_test outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/test.jsonl \
  --save_dir outputs/wrapper/fewrel/unseen_10_seed_0
```

### Train all 30 folds (FewRel & Wiki-ZSL, $m \in \{5, 10, 15\}$, 5 seeds)
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export HF_DATASETS_CACHE=/tmp/hf_datasets_cache_$USER

for m in 5 10 15; do
  python wrapper.py main_many \
    --data_dir_pattern "outputs/data/splits/zero_rte/fewrel/unseen_${m}_seed_*" \
    --save_dir outputs/wrapper/fewrel
done

for m in 5 10 15; do
  python wrapper.py main_many \
    --data_dir_pattern "outputs/data/splits/zero_rte/wiki/unseen_${m}_seed_*" \
    --save_dir outputs/wrapper/wiki
done
```

---

## 4. ZeroRC Evaluation

ZeroRC prompts the trained `extractor_final` decoder with `Head Entity : {head} , Tail Entity : {tail} , Relation :`, applies `LabelConstraint` over the unseen candidate relations (reading first-token logits from `scores[0]`), filters Wiki-ZSL by `zerorc_included == True` (ZS-BERT protocol) while keeping all triplets on FewRel, and computes **Macro P / R / F1**.

### Evaluate a single fold
```bash
# FewRel
CUDA_VISIBLE_DEVICES=0 python wrapper.py run_eval_zerorc \
  --path_model outputs/wrapper/fewrel/unseen_10_seed_0/extractor_final \
  --path_test outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/test.jsonl \
  --dataset_name fewrel

# Wiki-ZSL
CUDA_VISIBLE_DEVICES=0 python wrapper.py run_eval_zerorc \
  --path_model outputs/wrapper/wiki/unseen_10_seed_0/extractor_final \
  --path_test outputs/data/splits/zero_rte/wiki/unseen_10_seed_0/test.jsonl \
  --dataset_name wiki
```

### Evaluate all folds and compute 5-seed Macro P / R / F1 averages
```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

for m in 5 10 15; do
  python wrapper.py run_eval_zerorc_many \
    --path_model_pattern "outputs/wrapper/fewrel/unseen_${m}_seed_*/extractor_final" \
    --data_dir outputs/data/splits/zero_rte/fewrel \
    --dataset_name fewrel

  python wrapper.py run_eval_zerorc_many \
    --path_model_pattern "outputs/wrapper/wiki/unseen_${m}_seed_*/extractor_final" \
    --data_dir outputs/data/splits/zero_rte/wiki \
    --dataset_name wiki
done
```

Per-fold predictions and metrics are saved to:
- `outputs/wrapper/{dataset}/unseen_{m}_seed_{s}/extractor_final/pred_out_zerorc_{dataset}.jsonl`
- `outputs/wrapper/{dataset}/unseen_{m}_seed_{s}/extractor_final/results_zerorc_{dataset}.json`

---

## 5. Full Background Reproduction (`nohup`)

### Step A: Train all 30 folds (`outputs/logs/reproduce_zerorc.log`)
```bash
nohup bash -c '
set -e
source .venv_rp/bin/activate
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export HF_DATASETS_CACHE=/tmp/hf_datasets_cache_$USER

for m in 5 10 15; do
  python wrapper.py main_many \
    --data_dir_pattern "outputs/data/splits/zero_rte/fewrel/unseen_${m}_seed_*" \
    --save_dir outputs/wrapper/fewrel
done

for m in 5 10 15; do
  python wrapper.py main_many \
    --data_dir_pattern "outputs/data/splits/zero_rte/wiki/unseen_${m}_seed_*" \
    --save_dir outputs/wrapper/wiki
done
' > outputs/logs/reproduce_zerorc.log 2>&1 &
```

### Step B: Evaluate ZeroRC (`outputs/logs/eval_zerorc_fewrel.log` & `outputs/logs/eval_zerorc_wiki.log`)
Run after training finishes (or run each dataset on a separate free GPU):

```bash
# FewRel ZeroRC evaluation
nohup bash -c '
set -e
source .venv_rp/bin/activate
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

for m in 5 10 15; do
  python wrapper.py run_eval_zerorc_many \
    --path_model_pattern "outputs/wrapper/fewrel/unseen_${m}_seed_*/extractor_final" \
    --data_dir outputs/data/splits/zero_rte/fewrel \
    --dataset_name fewrel
done
' > outputs/logs/eval_zerorc_fewrel.log 2>&1 &

# Wiki-ZSL ZeroRC evaluation
nohup bash -c '
set -e
source .venv_rp/bin/activate
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0

for m in 5 10 15; do
  python wrapper.py run_eval_zerorc_many \
    --path_model_pattern "outputs/wrapper/wiki/unseen_${m}_seed_*/extractor_final" \
    --data_dir outputs/data/splits/zero_rte/wiki \
    --dataset_name wiki
done
' > outputs/logs/eval_zerorc_wiki.log 2>&1 &
```

---

## Citation

```bibtex
@inproceedings{chia-etal-2022-relationprompt,
    title = "{R}elation{P}rompt: Leveraging Prompts to Generate Synthetic Data for Zero-Shot Relation Triplet Extraction",
    author = "Chia, Yew Ken  and
      Bing, Lidong  and
      Poria, Soujanya  and
      Si, Luo",
    booktitle = "Findings of the Association for Computational Linguistics: ACL 2022",
    month = may,
    year = "2022",
    address = "Dublin, Ireland",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2022.findings-acl.5",
    doi = "10.18653/v1/2022.findings-acl.5",
    pages = "45--57",
}
```
