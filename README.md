# TEAM_11918｜太陽能板瑕疵檢測與根因分析

本程式重現最後提交的 `submission_v5.json`。兩個原 YOLO 分割模型負責定位。EO 使用原始 ResNet-18 裂紋機率與跨影格投票。IR 使用每個模型候選與歷史預測的兩個 IoU 分數，分別判定熱斑及同位置的一般模組。輸出的四角取自當次分割模型。

原始裂紋分類器只保存 496 張 EO 影像、13,391 個候選的機率，精確重現使用這份機率，全訓練模式保留分類器的完整訓練與機率推論程式，重訓輸出另存於 `work/retrained/`。

## 資料放置

主辦單位提供的影像與訓練標註由參賽者另行取得。解壓縮後，在本目錄開啟 Linux 終端機。將 `SOLAR_DATA` 設為官方資料根目錄的絕對路徑。相同檔名的 EO／IR 為一對；程式按各自影像座標處理。

```text
$SOLAR_DATA/
├── train/
│   ├── EO/image/*.jpg       EO 訓練影像
│   ├── EO/label/*.json      EO 的 LabelMe 標註
│   ├── IR/image/*.jpg       IR 訓練影像
│   └── IR/label/*.json      IR 的 LabelMe 標註
├── test/
│   ├── EO/image/*.jpg       696 張 EO 測試影像
│   └── IR/image/*.jpg       696 張 IR 測試影像
└── supplement/train_groups.csv
```

資料放在本專案下的 `data/` 時可直接使用預設值。封裝內的 `resources/test_images.csv` 是官方清單，決定輸出鍵值及順序。推論只須測試影像；訓練另須 `train/` 和 `supplement/`。

## CPU 精確重現

實測為 Ubuntu 24.04.3、Python 3.12.3、Intel Core i7-13700、12 個工作程序。依下列方式安裝數值與幾何套件。此路徑讀取兩個原分割模型的原始候選與官方 EO 測試影像，重新執行 ORB、RANSAC、跨影格投票及最後組裝。候選檔位於投票與最終類別判定之前。

```bash
export SOLAR_DATA=/absolute/path/to/official-data
python3.12 -m venv .venv-cpu
.venv-cpu/bin/python -m pip install -r requirements.txt
export GEOMETRY_PYTHON="$PWD/.venv-cpu/bin/python"
bash reproduce.sh cpu
```

已在獨立目錄以隨附的分數檔完成 CPU 重現，12 個工作程序耗時 29.35 秒。`cmp` 確認輸出與留存的 v5 逐位元相同。可用 `VOTE_WORKERS=6 bash reproduce.sh cpu` 依實際 CPU 數調整併行度。

## 從測試影像與已保存資源推論

模型環境使用 NVIDIA RTX A6000 48 GB 一張、AMD EPYC 7343（6 核配額）、系統記憶體配額 24 GiB。GPU 環境為 NVIDIA PyTorch 25.10、CUDA 13.0、Python 3.12.3、PyTorch 2.9.0a0+145a3a7bda.nv25.10、torchvision 0.24.0a0+094e7af5、Ultralytics 8.4.226、NumPy 2.1.0、OpenCV 5.1.0.95、Shapely 2.2.0。後處理採用上節的 `requirements.txt`。

若已有上述 GPU Python 環境，沿用前節的 `SOLAR_DATA` 與 `GEOMETRY_PYTHON`，指定模型直譯器後即可執行。

```bash
export MODEL_PYTHON=/absolute/path/to/gpu-env/bin/python
bash reproduce.sh images
```

亦可依 Dockerfile 建立 GPU 環境，在可使用 NVIDIA Container Toolkit 的 Linux 主機執行下列指令。容器只負責兩個 YOLO 模型；同一份專案目錄保留中間輸出，之後由 CPU 環境完成精確組裝。

```bash
docker build -t team11918-v5 - < Dockerfile
docker run --rm --gpus 'device=0' --shm-size=8g \
  -v "$PWD:/project" -v "$SOLAR_DATA:/dataset:ro" \
  -e SOLAR_DATA=/dataset team11918-v5 bash reproduce.sh models
bash reproduce.sh finish
```

分機執行時，將 GPU 階段的 `work/eo.json`、`work/ir.json` 放到 CPU 主機的同一相對位置。兩個模態各有 696 張測試影像。改用 IR 分數檔前的端到端測時為模型階段 805.27 秒、CPU 階段 28.15 秒，合計 833.42 秒，平均 0.599 秒／張。NVML 每 0.2 秒取樣，兩次推論程序的最大顯示記憶體用量為 2.68 GiB。Dockerfile 提供相應的環境建置配方。

## 從原始訓練資料重新訓練

訓練使用表列的 GPU Python；後處理使用相同 CPU Python。在空白解壓目錄執行上一節的兩個環境設定，再執行：

```bash
bash reproduce.sh train
```

如果 GPU 環境與 CPU 環境分別在容器與主機，可在 GPU 容器內另建 CPU 虛擬環境，然後由同一容器完成訓練、模型推論與 CPU 後處理：

```bash
docker run --rm --gpus 'device=0' --shm-size=8g \
  -v "$PWD:/project" -v "$SOLAR_DATA:/dataset:ro" -e SOLAR_DATA=/dataset \
  team11918-v5 bash -ec '
    python -m venv /tmp/v5-cpu
    /tmp/v5-cpu/bin/python -m pip install -r requirements.txt
    GEOMETRY_PYTHON=/tmp/v5-cpu/bin/python bash reproduce.sh train
  '
```

腳本依序轉換標註、訓練 IR 全資料模型（1280，批次 8，40 輪）及 EO 三段模型（1920，批次 4；分組資料 40 輪、全資料 15 輪排程的第 3 輪、全資料續訓 10 輪）。裂紋分類器由 ImageNet-1K ResNet-18 初始化，使用 8,636 片 EO 裁片訓練 8 輪，再逐候選重新計算機率。原模型各階段有效訓練時間加上分類器重跑測時合計約 2 小時 27 分。

`train` 在 `work/retrained/` 保存三個重訓權重、當次機率及 `submission.json`。固定兩個原分割模型及種子重訓分類器 6 次，最終裂紋數為 16–51，與原檔不同的影像數為 6–54；此為已實測範圍。自訂目的檔可放在第二個參數，例如 `bash reproduce.sh cpu /tmp/submission_v5.json`。

## 程式與資源

| 檔案 | 角色 |
| --- | --- |
| `src/prep_yolo.py`、`src/common.py` | 官方標註格式轉換、分組、路徑、影像與四角幾何。 |
| `src/train.py`、`src/infer.py` | 分割模型訓練、翻轉／放大推論、遮罩與類別信心匯出。 |
| `scripts/crack_crop_cls.py` | 由官方 EO 影像與標註產生裁片，訓練 ResNet-18，或以指定權重估機率。 |
| `scripts/crack_propagate.py`、`src/build.py` | EO 跨影格投票、IR 多邊形比對、文字、去重與序列化。 |
| `config/v5.json` | 最終門檻、幾何設定與實際寫入的兩句根因文字。 |
| `weights/eo.pt`、`weights/ir.pt` | 原 EO、IR 分割模型的參數。各 1,077 個 state_dict 張量均逐值核對；檔內已移除訓練日誌、Git 資訊及機器路徑。 |
| `weights/yolo11l-seg.pt`、`weights/resnet18-f37072fd.pth` | 官方 COCO 與 ImageNet-1K 起始權重。附隨的授權聲明在 `weights/licenses/`。 |
| `cache/eo.json`、`cache/ir.json` | CPU 重現所讀取的原分割候選、遮罩擬合四角與分數。 |
| `resources/crack_scores.json` | 原提交時的裂紋分類機率，按原候選順序排列。 |
| `resources/ir_reference.json` | 696 張 IR 影像、28,013 個候選的逐類最大 IoU，列順序與 `cache/ir.json` 的原模型候選相同。 |
| `scripts/prepare_reference.py`、`src/ir_reference.py` | 驗證歷史輸入、計算多邊形 IoU，將兩欄分數對應到當次模型候選。 |
| `reproduce.sh`、`requirements.txt`、`Dockerfile` | 完整執行入口、CPU 套件與 GPU 環境。 |

起始權重來源：[Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)（AGPL-3.0 或商用授權）、[torchvision ResNet-18](https://docs.pytorch.org/vision/stable/models/generated/torchvision.models.resnet18.html)（程式 BSD-3-Clause；預訓練資料另適用 [ImageNet 條款](https://www.image-net.org/download.php)）。


## 預期輸出

`submission_v5.json` 為 UTF-8、6,971,947 位元組；1,392 張圖像、63,752 個物件，其中 solar_panel 62,537、hotspot 1,162、crack 53。
