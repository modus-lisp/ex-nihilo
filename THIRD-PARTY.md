# Third-party notices

ex-nihilo is MIT (LICENSE). No code from another project is copied into it,
so no other license applies to it. These projects were read as its
specification, and it owes them its understanding of the models:

**stable-diffusion.cpp** (leejet/stable-diffusion.cpp, MIT) -- the design.
`docs/design.md` was written from its Qwen-Image-2.1 code, read at `5a1ba5d`:
the transformer, the prompt's conditioning, the text encoder, Wan's VAE and
the flow-matching schedule, including Turbo's eight sigmas
(`+turbo-sigmas+` in `src/generate.lisp`). `inspect/ref_dit.py` follows that
design.

**diffusers** (huggingface/diffusers, Apache-2.0) -- the checkpoint's tensor
names, the VAE (`inspect/ref_vae.py` was written from
`autoencoder_kl_qwenimage21.py`), and editing: `QwenImage21Pipeline`'s prompt
template and picture sizes, and `QwenImage21Rope`'s positions and the
block-causal mask in its transformer.

**transformers** (huggingface/transformers, Apache-2.0) -- Qwen3-VL's vision
tower and how its text model reads a picture: `modeling_qwen3_vl.py` and
`vision_utils.py`, the source of `inspect/ref_vision.py`. These cover the
patch order, the position table's resampling, the 2-D rotary embedding,
deepstack and the interleaved M-RoPE.

**ggml** (ggml-org/ggml, MIT) -- the conventions the GGUF files and the
references assume: tensor dimension order, `ggml_timestep_embedding`, and
the tanh GELU. The `inspect/` references read the GGUF files with llama.cpp's
`gguf-py` (MIT); it is not distributed here.

The CUDA attention on the tensor cores follows the FlashAttention-2 algorithm
(Tri Dao, 2023), from the paper.

ex-nihilo runs on [illatio](https://github.com/modus-lisp/illatio): its GGUF
reader, tokenizer, the text model's forward pass and many kernels. Parts of
illatio are ported from ggml, ds4 and llm.c; its own THIRD-PARTY.md lists
them and carries their notices.

The weights are not part of this repository; they are the Qwen team's,
under their own licenses (Qwen-Image-2.1's is research / non-commercial, see
`docs/research.md`; Qwen3-VL's is Apache-2.0). The Lisp code is unaffected.
