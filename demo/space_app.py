"""Run the three-view Gradio demo with CUDA or CPU inference."""
import os
from pathlib import Path
import sys

for variable in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ.setdefault(variable, "2")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

from app import RenderRequest, create_app, parse_args
from usage import UsageCounter


class SpaceWorker:
    def __init__(self, engine):
        self.engine = engine
        self.info = engine.info

    def close(self):
        pass

    def call(self, operation, scene, **params):
        if operation == "load":
            return self.engine.load(scene)
        if operation == "slice":
            return self.engine.slice(scene, **params)
        if operation == "mesh":
            return self.engine.mesh(scene)
        if operation == "render":
            return self.engine.render(scene, **params)
        raise ValueError("Unknown operation")


if __name__ == "__main__":
    args = parse_args()
    args.cache_dir = Path(os.environ.get("SAX_NERF_DEMO_CACHE", "/tmp/sax-nerf-demo"))
    # Set visibility before Gradio or PyTorch can initialize CUDA.
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu_id
    if args.cuda_home:
        os.environ["CUDA_HOME"] = str(args.cuda_home)
    if args.cxx:
        os.environ["CXX"] = str(args.cxx)
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", str(args.cache_dir / "torch-extensions"))

    import gradio as gr
    import torch
    from space_engine import SpaceEngine

    torch.set_num_threads(2)
    engine = SpaceEngine(args.cache_dir, weights_dir=args.weights_dir)
    # Local Gradio previews use the same render queue without Space statistics.
    usage = UsageCounter.from_env() if os.environ.get("SPACE_ID") else None
    if usage is not None:
        usage.start()
    resources = create_app(args, worker_override=SpaceWorker(engine), usage=usage, hosted=True)

    def render_xray(request, progress=gr.Progress()):
        return resources.state.render_projection(RenderRequest.model_validate(request), progress=progress)

    with gr.Blocks(analytics_enabled=False, title="SAX-NeRF · CVPR 2024") as demo:
        request = gr.JSON(visible=False)
        result = gr.JSON(visible=False)
        trigger = gr.Button(visible=False)
        trigger.click(render_xray, inputs=request, outputs=result, api_name="render_xray")
    demo.queue(default_concurrency_limit=1)
    live_app, _, _ = demo.launch(
        server_name=os.environ.get("GRADIO_SERVER_NAME", "0.0.0.0"),
        server_port=int(os.environ.get("GRADIO_SERVER_PORT", 7860)),
        prevent_thread_lock=True, ssr_mode=False, show_error=True, show_api=False,
    )
    live_app.router.routes[0:0] = resources.router.routes
    print(f"SAX-NeRF Gradio demo is ready on {engine.info['device']}", flush=True)
    demo.block_thread()
