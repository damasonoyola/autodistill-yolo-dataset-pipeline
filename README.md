# Autodistill YOLO Dataset Pipeline

Builds a YOLO object detection dataset without labeling anything by hand. It grabs images, labels them automatically with [GroundedSAM](https://github.com/autodistill/autodistill-grounded-sam) from a text prompt, and writes out a dataset ready to train on.

The example here is soda cans: 129 photos of red, green and blue cans, labeled from the prompt `"soda can"`.

```mermaid
flowchart LR
    A["scrape_soda_cans.py<br/><sub>Bing image search</sub>"] --> B["data/red, green, blue"]
    B --> C["autolabel.py<br/><sub>GroundedSAM + text prompt</sub>"]
    C --> D["data/labeled<br/><sub>YOLO dataset + data.yaml</sub>"]
    D --> E["preview_labels.py<br/><sub>check the boxes</sub>"]
    D -.-> F["train a YOLO model<br/><sub>next step, not in this repo</sub>"]
```

## How it works

[Autodistill](https://github.com/autodistill/autodistill) uses a large model that's good at finding things from a text description but too slow to run everywhere (GroundedSAM: Grounding DINO for boxes, Segment Anything for masks). It labels your images, and those labels become the training data for a small, fast model like YOLO. Big model teaches, small model learns.

All you give it is a mapping from prompt to class name, in `autolabel.py`:

```python
CaptionOntology({"soda can": "soda can"})
```

## Setup

Needs Python 3 and, realistically, an NVIDIA GPU. `requirements.txt` pins the CUDA 12.8 builds of PyTorch.

```sh
git clone https://github.com/damasonoyola/autodistill-yolo-dataset-pipeline.git
cd autodistill-yolo-dataset-pipeline

python3 -m venv venv/autodistill
source venv/autodistill/bin/activate
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cu128
```

The CUDA builds of PyTorch are only on PyTorch's own package index, which is what the extra URL is for. The install is several GB.

The models download from Hugging Face, so you need a free read token from [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens). Put it in a `.env` file in the project folder:

```
HF_TOKEN=hf_your_token_here
```

`.env` is in `.gitignore`, so it won't get committed.

## Usage

### 1. Get images (optional)

Sample images are already in `data/`. To scrape new ones:

```sh
python scrape_soda_cans.py --max-num 50
```

It runs a few Bing searches per color and saves up to `--max-num` images per color into `data/<color>/`. To scrape something else, change `COLOR_QUERIES` at the top of the script.

### 2. Label

```sh
python autolabel.py
```

Copies the color folders into `data/all/` (Autodistill doesn't look in subfolders), then labels everything. The first run downloads a few GB of model weights, so it's slow once.

Output goes to `data/labeled/`:

- `train/` and `valid/`: images and YOLO label files, already split
- `data.yaml`: class names and paths, which YOLO training reads directly

### 3. Check the labels

```sh
python preview_labels.py
```

Draws the masks, boxes and class names on the first 16 training images and saves them to `data/preview/`. Worth a look before training, because auto labels aren't always right. If cans are missed or boxes are off, try a different prompt or better source images.

## Next

Train a YOLO model on `data/labeled/data.yaml`, for example with [Ultralytics](https://docs.ultralytics.com) (already in the requirements). That part isn't in this repo yet.
