"""One-time export of openai/whisper-small to int8 ONNX.

Exports an fp32 ONNX graph, merges the decoders, then quantizes to 8-bit
(the same recipe as the original whisper-base export: dynamic quantization,
per_channel=False). Output lands in ./<out>/onnx/{encoder_model,decoder_model_merged}.onnx.

Needs network access once to download the checkpoint from the HF hub; after this,
models.py runs fully offline (it sets HF_HUB_OFFLINE=1 itself).

Run:  venv/bin/python export_whisper.py                # whisper-small, int8
      venv/bin/python export_whisper.py --repo openai/whisper-base --out whisper-base
"""

import argparse
import os
import shutil
from pathlib import Path

import torch

_HERE = Path(__file__).resolve().parent


def _py314_optimum_shim():
    """Python 3.14 made functools.partial a descriptor: a partial stored as a class
    attribute now binds the instance as its first argument when accessed on one.
    optimum stores NORMALIZED_CONFIG_CLASS = SomeNormalizedConfig.with_args(...) as
    class attributes, so on 3.14 every instance access injects the config object as
    the first parameter ("got multiple values for argument 'allow_new'").
    Wrap with_args to return a descriptor-free callable; must run BEFORE optimum's
    exporter modules are imported, while the class attributes are created.
    """
    import functools

    from optimum.utils import normalized_config as nc

    class StaticPartial:
        """functools.partial without the descriptor protocol."""

        def __init__(self, fn, *args, **kwargs):
            self._partial = functools.partial(fn, *args, **kwargs)

        def __call__(self, *args, **kwargs):
            return self._partial(*args, **kwargs)

        @property
        def func(self):
            return self._partial.func

        @property
        def args(self):
            return self._partial.args

        @property
        def keywords(self):
            return self._partial.keywords

    @classmethod
    def with_args(cls, allow_new=False, **kwargs):
        return StaticPartial(cls, allow_new=allow_new, **kwargs)

    nc.NormalizedConfig.with_args = with_args


def _convert_fp16(paths):
    """fp16 conversion with fp32 inputs/outputs (CUDA EP runs the math in fp16)."""
    import onnx
    from onnxruntime.transformers import onnx_model as om

    for path in paths:
        model = onnx.load(str(path))
        m = om.OnnxModel(model)
        # no symbolic shape inference: the graphs were inferred at export, and
        # running it again here mangles the merged decoder's cache subgraph
        m.convert_float_to_float16(keep_io_types=True, use_symbolic_shape_infer=False)
        onnx.save(m.model, str(path))
        print(f"  {path.name}: fp16")


def _quantize_int8(paths):
    """Dynamic int8 quantization, mirroring the original whisper-base export config."""
    from optimum.onnxruntime import ORTQuantizer
    from optimum.onnxruntime.configuration import AutoQuantizationConfig

    qconfig = AutoQuantizationConfig.avx2(is_static=False, per_channel=False)
    for path in paths:
        quantizer = ORTQuantizer.from_pretrained(path.parent, file_name=path.name)
        quantizer.quantize(quantization_config=qconfig, save_dir=path.parent)
        # quantize() writes <stem>_quantized.onnx; replace the fp32 original with it
        quantized = path.parent / f"{path.stem}_quantized.onnx"
        quantized.replace(path)
        print(f"  {path.name}: {path.stat().st_size / 1e6:.1f} MB (int8)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default="openai/whisper-small")
    parser.add_argument("--out", default="whisper-small", help="output model dir (relative to src/)")
    parser.add_argument("--fp32", action="store_true", help="keep full fp32 weights (skip int8 quantization)")
    parser.add_argument("--fp16", action="store_true", help="convert to fp16 (half size, CUDA-fast, fp32 IO)")
    args = parser.parse_args()

    OUT = _HERE / args.out
    REPO = args.repo

    # network is only needed for the checkpoint download; clear the offline flags
    # models.py normally sets.
    os.environ.pop("HF_HUB_OFFLINE", None)
    os.environ.pop("TRANSFORMERS_OFFLINE", None)

    _py314_optimum_shim()

    # clean out any previous export in the target dir
    onnx_dir = OUT / "onnx"
    if onnx_dir.exists():
        shutil.rmtree(onnx_dir)
    (OUT / "quantize_config.json").unlink(missing_ok=True)
    for stale in OUT.glob("*.onnx"):
        stale.unlink()

    print(f"exporting {REPO} to onnx (fp32 graph) ...")
    from optimum.exporters.onnx import main_export

    main_export(
        REPO,
        output=str(OUT),
        task="automatic-speech-recognition-with-past",
        device="cuda" if torch.cuda.is_available() else "cpu",
        do_validation=False,
        # default post-processing (no no_post_process): optimum merges the
        # decoders itself AND leaves the separate decoder graphs in place —
        # those separate graphs are what we convert; they convert cleanly,
        # unlike the merged graph whose cache If-subgraph breaks.
    )

    # optimum writes the onnx files next to the configs; move them into the
    # onnx/ subfolder that models.py loads from (subfolder="onnx").
    onnx_dir.mkdir(exist_ok=True)
    for f in sorted(OUT.glob("*.onnx")):
        shutil.move(str(f), str(onnx_dir / f.name))
    # the subfolder needs the real model config too: ORTQuantizer.from_pretrained
    # below auto-generates a default WhisperConfig (tiny's dims!) and saves it as
    # onnx/config.json, which then poisons the decoder config at load time.
    shutil.copy2(OUT / "config.json", onnx_dir / "config.json")
    # generation config lives in the subfolder as well: ORTModelForSpeechSeq2Seq
    # loads it with subfolder="onnx" and silently falls back to a bare
    # GenerationConfig without lang_to_id/task_to_id if it's missing.
    shutil.copy2(OUT / "generation_config.json", onnx_dir / "generation_config.json")

    # optimum writes the onnx files next to the configs; move them into the
    # onnx/ subfolder that models.py loads from (subfolder="onnx").
    onnx_dir.mkdir(exist_ok=True)
    for f in sorted(OUT.glob("*.onnx")):
        shutil.move(str(f), str(onnx_dir / f.name))
    # the subfolder needs the real model config too: ORTQuantizer.from_pretrained
    # below auto-generates a default WhisperConfig (tiny's dims!) and saves it as
    # onnx/config.json, which then poisons the decoder config at load time.
    shutil.copy2(OUT / "config.json", onnx_dir / "config.json")
    # generation config lives in the subfolder as well: ORTModelForSpeechSeq2Seq
    # loads it with subfolder="onnx" and silently falls back to a bare
    # GenerationConfig without lang_to_id/task_to_id if it's missing.
    shutil.copy2(OUT / "generation_config.json", onnx_dir / "generation_config.json")

    # fp16: convert the separate graphs with optimum's internal converter and
    # keep them separate. Empirically (whisper-small):
    #   - the merged graph does NOT survive fp16 conversion with any standard
    #     tool (cache If-subgraph type errors / outer-scope outputs);
    #   - the separate graphs convert cleanly (use_symbolic_shape_infer=False —
    #     with it, the converter mangles the graph), and optimum loads the
    #     separate layout natively.
    # Result verified: identical transcripts to fp32, ~2x faster on CUDA.
    if args.fp16:
        print("converting to fp16 ...")
        _convert_fp16([
            onnx_dir / "encoder_model.onnx",
            onnx_dir / "decoder_model.onnx",
            onnx_dir / "decoder_with_past_model.onnx",
        ])

    if not args.fp16:
        # fp32/int8 ship the merged decoder (single session, smaller)
        from optimum.onnx import merge_decoders

        print("merging decoders ...")
        merge_decoders(
            decoder=onnx_dir / "decoder_model.onnx",
            decoder_with_past=onnx_dir / "decoder_with_past_model.onnx",
            save_path=onnx_dir / "decoder_model_merged.onnx",
            strict=False,               # decoder with past omits constant cross-attention caches
        )
        (onnx_dir / "decoder_model.onnx").unlink()
        (onnx_dir / "decoder_with_past_model.onnx").unlink()

        if not args.fp32:
            print("quantizing to int8 ...")
            _quantize_int8(sorted(onnx_dir.glob("*.onnx")))
            # record the quantization recipe next to the models, like the original export
            import json
            (OUT / "quantize_config.json").write_text(json.dumps(
                {"mode": "dynamic int8", "per_channel": False, "repo": REPO}, indent=2
            ))

    print("\nexport done:")
    for f in sorted(onnx_dir.iterdir()):
        print(f"  onnx/{f.name}: {f.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
