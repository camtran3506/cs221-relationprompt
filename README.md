# RelationPrompt — Tái lập Zero-Shot Relation Classification (ZeroRC)

## 1. Giới thiệu về Repository

Repository này được phát triển và tùy chỉnh từ mã nguồn gốc [`declare-lab/RelationPrompt`](https://github.com/declare-lab/RelationPrompt) (*ACL Findings 2022*) nhằm tái lập hoàn chỉnh bài toán **Zero-Shot Relation Classification (ZeroRC)** trên hai bộ dữ liệu **Wiki-ZSL** và **FewRel** với các mức số lượng nhãn unseen $m \in \{5, 10, 15\}$ (trung bình qua 5 seeds `0..4`, đánh giá theo **Macro Precision / Macro Recall / Macro F1** — tương ứng **Table 4** của bài báo RelationPrompt và **Table 3** của bài báo G-NSR).

**Các điểm đã bổ sung & chỉnh sửa chính so với repo gốc:**
- **Bổ sung đầy đủ pipeline inference & evaluation cho ZeroRC** (do repo gốc chỉ có code ZeroRTE): thêm `predict_zerorc()`, `score_zerorc()`, `run_eval_zerorc()`, `run_eval_zerorc_many()` trong `wrapper.py`, cùng chế độ `from_first_token=True` và xử lý va chạm token đầu trong `LabelConstraint` (`generation.py`).
- **Tương thích môi trường hiện đại:** cập nhật code hỗ trợ Python 3.10–3.12, PyTorch 2.x (CUDA 12), `transformers` 4.36–4.57 (khắc phục lỗi `clean_up_tokenization_spaces` & `max_new_tokens` khi GPT-2 sinh dữ liệu synthetic trong `modeling.py`), và Pydantic v1/v2 (`utils.py`).

---

## 2. Phần cứng & Môi trường thực nghiệm

Toàn bộ kết quả tái lập trong repository này được thực nghiệm trên cấu hình:

| Thành phần | Thông số thực tế |
| :--- | :--- |
| **GPU** | NVIDIA GeForce RTX 4090 (24 GB VRAM) — Driver `555.42.06` |
| **CPU** | Intel(R) Core(TM) i7-7700K @ 4.20GHz (8 threads) |
| **RAM** | 24 GB |
| **Môi trường phần mềm** | Python `3.12.2`, PyTorch `2.11.0+cu128`, Transformers `4.57.6`, Datasets `3.6.0` |

---

## 3. Kết quả thực nghiệm so với bài báo gốc

Bảng đối chiếu điểm **Macro P / Macro R / Macro F1 (%)** trung bình qua 5 seeds (`0..4`) giữa **bài báo gốc** (Table 4 RelationPrompt / Table 3 G-NSR) và **kết quả tự chạy** trên repository này:

| Setting | Phiên bản | Wiki-ZSL P | Wiki-ZSL R | **Wiki-ZSL F1** | FewRel P | FewRel R | **FewRel F1** |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **$m = 5$** | Paper gốc | 70.66 | 83.75 | **76.63** | 90.15 | 88.50 | **89.30** |
| **$m = 5$** | Tự chạy | 85.30 | 85.71 | **85.50** | 91.59 | 91.02 | **91.30** |
| **$m = 5$** | *Chênh lệch* | *+14.64* | *+1.96* | ***+8.87*** | *+1.44* | *+2.52* | ***+2.00*** |
| **$m = 10$** | Paper gốc | 68.51 | 74.76 | **71.50** | 80.33 | 79.62 | **79.96** |
| **$m = 10$** | Tự chạy | 71.85 | 71.75 | **71.79** | 81.21 | 80.50 | **80.85** |
| **$m = 10$** | *Chênh lệch* | *+3.34* | *-3.01* | ***+0.29*** | *+0.88* | *+0.88* | ***+0.89*** |
| **$m = 15$** | Paper gốc | 63.69 | 67.93 | **65.74** | 74.33 | 72.51 | **73.40** |
| **$m = 15$** | Tự chạy | 64.56 | 66.55 | **65.53** | 72.31 | 71.53 | **71.91** |
| **$m = 15$** | *Chênh lệch* | *+0.87* | *-1.38* | ***-0.21*** | *-2.02* | *-0.98* | ***-1.49*** |
| **Trung bình** | Paper gốc | — | — | **71.29** | — | — | **80.89** |
| **Trung bình** | Tự chạy | — | — | **74.27** | — | — | **81.35** |

- **Trung bình chung cả 6 settings ($m \in \{5, 10, 15\}$ trên 2 datasets):** Paper gốc = **76.09**, Tự chạy = **77.81** (chênh lệch **+1.72**).

---

## 4. Lưu trữ Logs & File kết quả đối chứng (Proof)

Các file log và file JSON kết quả của toàn bộ 30 lần chạy (`2 datasets × 3 mức m × 5 seeds`) đã được lưu sẵn trực tiếp trong repository để làm đối chứng cho bảng thực nghiệm ở Mục 3:

- **Logs huấn luyện và đánh giá ZeroRC (`outputs/logs/`):**
  - `outputs/logs/reproduce_zerorc.log` — Log quá trình huấn luyện đầy đủ cả 30 runs (FewRel & Wiki-ZSL).
  - `outputs/logs/eval_zerorc_fewrel.log` — Log đánh giá ZeroRC và tổng hợp trung bình 5 seeds trên **FewRel** ($m = 5, 10, 15$).
  - `outputs/logs/eval_zerorc_wiki.log` — Log đánh giá ZeroRC và tổng hợp trung bình 5 seeds trên **Wiki-ZSL** ($m = 5, 10, 15$).
- **30 file kết quả chi tiết từng seed (`outputs/wrapper/`):**
  - `outputs/wrapper/{fewrel,wiki}/unseen_{5,10,15}_seed_{0..4}/extractor_final/results_zerorc_{fewrel,wiki}.json` — Chứa `precision`, `recall`, `score` (Macro F1) và `num_samples` cho từng fold.

*(Lưu ý: Trọng số mô hình và dữ liệu split gốc không push lên Git do giới hạn dung lượng GitHub; xem Mục 5 & 6 nếu muốn tải data và tự chạy lại từ đầu).*

Bạn có thể chạy nhanh lệnh sau ngay sau khi `git clone` để kiểm chứng trực tiếp bảng kết quả trên từ 30 file JSON:

```bash
python3 -c "
import glob, json
all_f1 = []
for ds in ['wiki', 'fewrel']:
    ds_f1 = []
    for m in [5, 10, 15]:
        files = sorted(glob.glob(f'outputs/wrapper/{ds}/unseen_{m}_seed_*/extractor_final/results_zerorc_{ds}.json'))
        recs = [json.load(open(f)) for f in files]
        p = sum(r['precision'] for r in recs) / len(recs) * 100
        r = sum(r['recall'] for r in recs) / len(recs) * 100
        f1 = sum(r['score'] for r in recs) / len(recs) * 100
        ds_f1.append(f1)
        all_f1.append(f1)
        print(f'{ds:6s} m={m:2d} ({len(recs)}/5 folds): P={p:.2f}, R={r:.2f}, F1={f1:.2f}')
    print(f'-> {ds.upper()} Avg F1: {sum(ds_f1)/len(ds_f1):.2f}\n')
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
pip install torch --index-url https://download.pytorch.org/whl/cu124   # hoặc cu128 nếu dùng driver CUDA 12.8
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

Hai base model `gpt2` và `facebook/bart-base` sẽ tự động được tải từ HuggingFace Hub khi chạy. Nếu muốn tải trước vào cache:

```bash
python -c "
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoModelForSeq2SeqLM
for m, cls in [('gpt2', AutoModelForCausalLM), ('facebook/bart-base', AutoModelForSeq2SeqLM)]:
    AutoTokenizer.from_pretrained(m)
    cls.from_pretrained(m)
"
```

*(Tùy chọn)* Có thể tải 2 pretrained checkpoint của tác giả cho `unseen_10_seed_0` để test nhanh bước đánh giá ZeroRC mà không cần train:

```bash
wget https://github.com/declare-lab/RelationPrompt/releases/download/v1.0.0/model_fewrel_unseen_10_seed_0.tar
wget https://github.com/declare-lab/RelationPrompt/releases/download/v1.0.0/model_wiki_unseen_10_seed_0.tar
tar -xf model_fewrel_unseen_10_seed_0.tar
tar -xf model_wiki_unseen_10_seed_0.tar
```

---

## 6. Hướng dẫn chạy tái lập ZeroRC

> **Lưu ý quan trọng khi chạy:**
> - Luôn ghim đúng **1 GPU** (`CUDA_VISIBLE_DEVICES=<id>`) để giữ nguyên effective batch size = `64 × 2 = 128` như trong bài báo (tránh `DataParallel` trên nhiều GPU làm thay đổi batch size).
> - Nếu dùng GPU có 12–16 GB VRAM, thêm `--batch_size 32 --grad_accumulation 4` vào lệnh `main` / `main_many` để giữ effective batch size = `128`.
> - Nếu đặt `HF_HOME` trên ổ mạng/NAS, hãy đặt `HF_DATASETS_CACHE=/tmp/hf_datasets_cache_$USER` để tránh bị treo khóa file (`flock`) của `datasets`.

### 6.1. Huấn luyện (Training)

Chạy 1 fold bất kỳ:
```bash
CUDA_VISIBLE_DEVICES=0 python wrapper.py main \
  --path_train outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/train.jsonl \
  --path_dev outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/dev.jsonl \
  --path_test outputs/data/splits/zero_rte/fewrel/unseen_10_seed_0/test.jsonl \
  --save_dir outputs/wrapper/fewrel/unseen_10_seed_0
```

Chạy toàn bộ 30 folds (`FewRel` và `Wiki-ZSL`, $m \in \{5, 10, 15\}$, 5 seeds `0..4`):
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

### 6.2. Đánh giá ZeroRC (Evaluation)

Đánh giá 1 fold:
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

Đánh giá toàn bộ các folds và tính trung bình 5 seeds:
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

### 6.3. Chạy ngầm toàn bộ bằng `nohup` (tách riêng log train và eval)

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
Chạy sau khi bước train hoàn tất (hoặc chạy song song hai tập trên 2 GPU trống khác nhau):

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
