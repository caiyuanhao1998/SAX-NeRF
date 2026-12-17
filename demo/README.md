# SAX-NeRF interactive demo

[Open the online demo](https://huggingface.co/spaces/CaiYuanhao/SAX-NeRF), or run the same interface locally.

The viewer links a **CT mesh with a movable slice plane**, an **X-ray projection**,
and a **CT slice**. The layout adapts to the window size. All 15 pretrained
scenes are available. The viewer uses the reconstructed radiodensity field;
dataset reference CT values are not displayed.

[![Three linked SAX-NeRF views](../fig/gradio_demo.png)](https://huggingface.co/spaces/CaiYuanhao/SAX-NeRF)

## Start

Both local entry points use a CUDA GPU for inference when PyTorch detects one.
With no visible CUDA device, they automatically run on CPU using Numba for the
hash encoder. To use the original SAX-NeRF environment, run these commands from
the repository root after following the installation steps in the main README.

```sh
conda activate sax_nerf
pip install -r demo/requirements.txt
python demo/run.py
```

Open **http://127.0.0.1:7864** in a browser with WebGL enabled. The first
reconstruction can take longer on CPU. TIGRE is optional for the demo.
For the Gradio interface, see [Run Gradio locally](#run-gradio-locally).

The first visit to a scene reconstructs its native CT from the pretrained
checkpoint and caches its mesh. Existing `data/<scene>_50.pickle` and
`pretrained/<scene>.tar` files are used when present; missing files are downloaded
from the SAX-NeRF Hugging Face dataset and model repositories. Subsequent visits
reuse the local cache. Choose a cache directory on a disk with sufficient space:

```sh
python demo/run.py --gpu-id 0 --cache-dir /path/with/space/sax-demo-cache
```

To prepare all 15 scenes for offline use:

```sh
python demo/run.py --prepare-all --cache-dir /path/with/space/sax-demo-cache
python demo/run.py --offline --cache-dir /path/with/space/sax-demo-cache
```

For a remote GPU machine, forward the local port with
`ssh -L 7864:127.0.0.1:7864 user@gpu-host`, then open the same localhost URL on
your own computer. The server binds to `127.0.0.1` by default.

## Controls

- Select a scene by clicking its thumbnail; all three panels update.
- Drag the mesh to rotate, scroll to zoom, and use the reset button to return
  to the initial view. Mesh opacity and slice-plane visibility are adjustable.
- Move the CT slider, scroll over the CT image, or drag the cyan handle in the
  mesh to change the slice. All three native X, Y, and Z planes are supported.
  A transparent plane marks the selected position without covering the mesh;
  the corresponding native CT slice is displayed in the right-hand panel.
- Click **Render X-ray projection** after rotating the mesh to render the
  corresponding viewing direction through SAX-NeRF. Resolution, exposure,
  and grayscale inversion can be changed. Previously rendered directions are
  cached; exposure and inversion reuse the raw projection.
- Download the full native-grid mesh as GLB, the CT slice as PNG, or the raw
  floating-point X-ray projection as NumPy `.npy`.

## Environments and options

The browser UI and model worker may use separate Python environments.
Install the CPU fallback dependency from `demo/requirements.txt` in the model
environment as well. To keep the original PyTorch 1.11 / Python 3.9 environment,
start the UI as follows.

```sh
# Run with a Python environment containing demo/requirements.txt.
python demo/app.py --model-python /path/to/sax_nerf/bin/python --gpu-id 0
```

Other options include `--port`, `--scene`, `--data-dir`, `--weights-dir`,
`--cuda-home`, and `--cxx`. Run `python demo/run.py --help` for the full list.
The ignored `demo/local_config.json` can store machine-specific defaults:

```json
{
  "ui_python": "/path/to/ui-env/bin/python",
  "model_python": "/path/to/sax_nerf/bin/python",
  "cache_dir": "/path/to/cache",
  "gpu_id": "0"
}
```

`run.py` uses `ui_python` when provided. The worker inherits the selected model
environment's build tools. A matching CUDA toolkit and compiler can be selected
with `--cuda-home` and `--cxx`; worker errors are recorded in
`<cache-dir>/worker.log`.

The interactive mesh is extracted from a subsampled CT grid to keep browser
interaction responsive. CT slices use the full native reconstruction, and
**Download mesh** extracts the full native-grid surface. X-rays use the original
SAX-NeRF neural ray renderer with deterministic sampling through the CT bounds.
The demo renders arbitrary viewing angles for exploration; it does not run the
held-out-view benchmark or report benchmark metrics.

All JavaScript dependencies are vendored locally. No CDN connection is needed
after the models and data have been cached. The Three.js MIT license is included
in `static/vendor/three/LICENSE`.

## Hugging Face Space

The [Space](https://huggingface.co/spaces/CaiYuanhao/SAX-NeRF) and the local
viewer share the HTML, styles, badges and JavaScript in `demo/static/`.
Gradio shows the selected device and the fraction of rays rendered for each
new X-ray view. Cached projections skip inference. The standalone viewer shows
a loading indicator and identifies itself as **Local demo**.

### Run Gradio locally

Use a separate Python 3.12 environment. The following example uses CUDA 12.8
with the matching PyTorch build and CUDA toolkit. For a CPU-only installation,
replace `cu128` with `cpu` throughout the PyTorch install command and skip
the `CUDA_HOME` setting. The mesh previews, scene metadata and default projections
are downloaded to the ignored `demo/hosted/` directory.

```sh
conda create -n sax_nerf_space python=3.12.12
conda activate sax_nerf_space
python -m pip install torch==2.9.1+cu128 torchvision==0.24.1+cu128 \
    --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r demo/requirements-space.txt
export CUDA_HOME=/usr/local/cuda-12.8
hf download CaiYuanhao/SAX-NeRF --repo-type space \
    --revision 3bf787fb9dca89201e75bf3d3861ec4a4753d4c4 \
    --include 'demo/hosted/*' --local-dir .
GRADIO_SERVER_NAME=127.0.0.1 python demo/space_app.py
```

Open **http://127.0.0.1:7860**. The app fetches missing native float32 CT volumes
from the [demo asset dataset](https://huggingface.co/datasets/CaiYuanhao/SAX-NeRF-demo-assets)
and uses the local checkpoint in `pretrained/` for new camera views, downloading
the published Lineformer checkpoint if missing.

The startup log and [health endpoint](http://127.0.0.1:7860/health) show the
selected device. Both entry points respect `CUDA_VISIBLE_DEVICES` by default.
Pass `--gpu-id 1` to select a specific card. A CUDA-enabled PyTorch build and
a matching toolkit with `nvcc` are needed to build the original CUDA hash
encoder on first use. The explicit CUDA wheel versions above also switch an
existing CPU-only Gradio environment to the CUDA build.

The Space counts successful manual renders and mesh downloads for today and
the last 30 days in Los Angeles time. Page loads, automatic previews and slice
browsing do not count. The hosted deployment uses a dedicated
`SPACE_STATS_TOKEN` secret or the secret named by `SPACE_STATS_TOKEN_NAME`.
Both local viewers hide the usage counters and skip statistics requests.
Only the deployed Space records successful uses.
