# RelationPrompt — Tái lập Zero-Shot Relation Classification (ZeroRC)

## 1. Giới thiệu về Repository

Repository này được tùy chỉnh từ mã nguồn gốc [`declare-lab/RelationPrompt`](https://github.com/declare-lab/RelationPrompt) (*ACL Findings 2022*) nhằm tái lập bài toán **Zero-Shot Relation Classification (ZeroRC)** trên hai bộ dữ liệu **Wiki-ZSL** và **FewRel** với các mức số lượng nhãn unseen $m \in \{5, 10, 15\}$ (trung bình qua 5 seeds `0..4`, đánh giá theo **Macro F1**).

**Các điểm đã bổ sung & chỉnh sửa chính so với repo gốc:**
- **Bổ sung đầy đủ pipeline inference & evaluation cho ZeroRC** (do repo gốc chỉ có code ZeroRTE)
- **Tương thích môi trường hiện đại:** cập nhật code hỗ trợ Python 3.10–3.12, PyTorch 2.x (CUDA 12), `transformers` 4.36–4.57.

---

## 2. Phần cứng thực nghiệm

Toàn bộ kết quả tái lập trong repository này được thực nghiệm trên cấu hình:

| Thành phần | Thông số thực tế |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4090 (24 GB VRAM) — Driver `555.42.06` |
| **CPU** | Intel(R) Core(TM) i7-7700K @ 4.20GHz (8 threads) |
| **RAM** | 24 GB |

---

## 3. Kết quả thực nghiệm

Bảng dưới đây ghi nhận kết quả **Macro F1 (%)** tự chạy (trung bình qua 5 seeds `0..4`) và mức chênh lệch so với paper:

| Setting | Chỉ số | Wiki-ZSL (Macro F1) | FewRel (Macro F1) |
| :---: | :--- | :---: | :---: |
| **$m = 5$** | Tự chạy | **85.50** | **91.30** |
| **$m = 5$** | *Chênh lệch so với paper* | *+8.87* | *+2.00* |
| **$m = 10$** | Tự chạy | **71.79** | **80.85** |
| **$m = 10$** | *Chênh lệch so với paper* | *+0.29* | *+0.89* |
| **$m = 15$** | Tự chạy | **65.53** | **71.91** |
| **$m = 15$** | *Chênh lệch so với paper* | *-0.21* | *-1.49* |

- **Trung bình chung cả 6 settings:** Tự chạy = **77.81** (chênh lệch **+1.72** so với paper).

---

## 4. Lưu trữ Logs & Kiểm chứng kết quả (Proof)

Toàn bộ log và file JSON kết quả của 30 lần chạy (`2 datasets × 3 mức m × 5 seeds`) được lưu trực tiếp trong repository để làm bằng chứng đối chiếu cho bảng thực nghiệm ở Mục 3:
- `outputs/logs/`: Chứa các file log huấn luyện và đánh giá ZeroRC cho FewRel & Wiki-ZSL.
- `outputs/wrapper/`: Chứa 30 file JSON kết quả từng fold (`results_zerorc_{fewrel,wiki}.json` gồm `precision`, `recall`, `score`, `num_samples`).

Chạy lệnh sau ngay sau khi `git clone` để tự động tổng hợp và đối chiếu lại toàn bộ số liệu ở Mục 3 từ 30 file JSON trong `outputs/wrapper/`:

```bash
python3 -c "
import glob, json
all_f1 = []
for ds in ['wiki', 'fewrel']:
    ds_f1 = []
    for m in (5, 10, 15):
        recs = [json.load(open(f)) for f in sorted(glob.glob(f'outputs/wrapper/{ds}/unseen_{m}_seed_*/extractor_final/results_zerorc_{ds}.json'))]
        p, r, f1 = [sum(x[k] for x in recs)/len(recs)*100 for k in ('precision','recall','score')]
        ds_f1.append(f1); all_f1.append(f1)
        print(f'{ds:6s} m={m:2d} ({len(recs)}/5 folds): P={p:.2f}, R={r:.2f}, F1={f1:.2f}')
    print(f'-> {ds.upper()} Avg F1: {sum(ds_f1)/len(ds_f1):.2f}')
print(f'Overall Avg F1 (6 settings): {sum(all_f1)/len(all_f1):.2f}')
"
```

---

## 5. Cài đặt môi trường & Tải dữ liệu

### 5.1. Tạo môi trường ảo và cài đặt thư viện

```bash
python3 -m venv .venv_rp
source .venv_rp/bin/activate

pip install --upgrade pip
# Thay cu124 bằng phiên bản phù hợp với CUDA Version trong nvidia-smi (hỗ trợ CUDA >= 11.8)
pip install torch --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

Kiểm tra tương thích gói và GPU:

```bash
pip check
python -c "import torch, wrapper; print('torch:', torch.__version__, '| cuda:', torch.cuda.is_available())"
```

### 5.2. Tải Dataset (`zero_rte_data.zip`) & Base Models

Tải và giải nén bộ split chuẩn (Wiki-ZSL & FewRel cho $m \in \{5, 10, 15\}$, seeds `0..4`):

```bash
wget https://github.com/declare-lab/RelationPrompt/releases/download/v1.0.0/zero_rte_data.zip
unzip zero_rte_data.zip
```

Dữ liệu giải nén sẽ nằm tại `outputs/data/splits/zero_rte/{fewrel,wiki}/unseen_{5,10,15}_seed_{0..4}/{train,dev,test}.jsonl`.

Hai base model `gpt2` và `facebook/bart-base` sẽ được thư viện `transformers` **tự động tải từ HuggingFace Hub ở lần đầu chạy bước huấn luyện (Mục 6.1 hoặc Bước A ở Mục 6.2)**. Nếu muốn tải sẵn 2 base model này vào cache trước khi huấn luyện (ví dụ để kiểm tra kết nối mạng trước hoặc chạy offline với `HF_HUB_OFFLINE=1`), chạy lệnh sau:

```bash
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
for m, cls in [('gpt2', AutoModelForCausalLM), ('facebook/bart-base', AutoModelForSeq2SeqLM)]:
    AutoTokenizer.from_pretrained(m)
    cls.from_pretrained(m)
"
```

---

## 6. Hướng dẫn chạy tái lập ZeroRC

> **Lưu ý quan trọng khi chạy:**
> - Nếu dùng GPU có 12–16 GB VRAM, thêm `--batch_size 32 --grad_accumulation 4` vào lệnh `main` / `main_many` để giữ effective batch size = `128`.

### 6.1. Chạy 1 fold

Phù hợp để kiểm tra nhanh pipeline hoạt động trên 1 fold (ví dụ `fewrel/unseen_10_seed_0`; đổi `fewrel` thành `wiki` nếu chạy trên Wiki-ZSL):

```bash
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=0
export HF_DATASETS_CACHE=/tmp/hf_datasets_cache_$USER

# 1. Huấn luyện Generator + Extractor + Extractor_final
python wrapper.py main \
  --path_train outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/train.jsonl \
  --path_dev outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/dev.jsonl \
  --path_test outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/test.jsonl \
  --save_dir outputs/wrapper/fewrel/unseen_10_seed_0

# 2. Đánh giá ZeroRC
python wrapper.py run_eval_zerorc \
  --path_model outputs/wrapper/fewrel/unseen_10_seed_0/extractor_final \
  --path_test outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/test.jsonl \
  --dataset_name fewrel
```

### 6.2. Tái lập toàn bộ 30 folds & xuất 3 file log

*(Nếu muốn chạy trực tiếp hoặc trong `tmux`/`screen`, bạn chỉ cần bỏ lớp bọc `nohup bash -c '...' > ... 2>&1 &` và chạy các lệnh bên trong).*

**Bước A — Huấn luyện toàn bộ 30 folds (`outputs/logs/reproduce_zerorc.log`):**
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

**Bước B — Đánh giá ZeroRC (`outputs/logs/eval_zerorc_fewrel.log` & `outputs/logs/eval_zerorc_wiki.log`):**
Chạy sau khi Bước A hoàn tất:

```bash
# Đánh giá ZeroRC trên FewRel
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

# Đánh giá ZeroRC trên Wiki-ZSL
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

## 7. Trích dẫn (Citation)

Nếu bạn sử dụng repository này cho nghiên cứu hoặc học tập, vui lòng trích dẫn bài báo gốc **RelationPrompt**:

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
