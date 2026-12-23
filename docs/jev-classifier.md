# Native Jev classifier

ExLLama's classifier uses its existing llama.cpp C++ backend. It performs text
inference with Jev-Omni's final-token hidden state and separate FP32 decision
head. It does not sample generated tokens. The classifier preserves ordered
choices, boolean `[false, true]` probabilities, and numeric rubric levels.

`akhilaaa3/Jev-Omni` is independent of TypeSafe's hosted Jev. Hosted APIs belong
in GenAI provider adapters. Image/audio/video inputs are explicitly rejected by
this implementation.

## API

```elixir
{:ok, classifier} = ExLLama.load_classifier(
  "/models/Jev-Omni-Q8_0.gguf", "/models/decision-head.bin",
  model_id: "akhilaaa3/Jev-Omni",
  model_options: [n_gpu_layers: 99],
  context_options: [n_ctx: 2048, n_batch: 256, n_ubatch: 256]
)

request = %GenAI.Classifier.Request{
  input: "The meeting starts at 10 AM. It is now 9 AM.",
  model: ExLLama.Classifier.model(classifier),
  questions: [
    %GenAI.Classifier.Question{
      id: "started", type: :boolean,
      instructions: "Has the meeting started?"
    },
    %GenAI.Classifier.Question{
      id: "route", type: :choice,
      instructions: "Which action best fits this state?",
      choices: [%{id: "wait", label: "Wait for the meeting"},
                %{id: "join", label: "Join an ongoing meeting"}]
    }
  ]
}

{:ok, result} = ExLLama.classify(classifier, request)
# Equivalent explicit Core routing:
{:ok, result} = GenAI.classify(request,
  provider: ExLLama.Classifier, classifier: classifier)
```

Load a backbone/head once. Each question runs a separate forward pass and owns
a private native context, freed on success and failure. A model resource mutex
serializes its classifier calls. This does not replace or reuse a generation
session's KV state. The native feature vector uses `llama_model_n_embd_out`,
pooling `NONE`, embedding mode and the last output token, without L2
normalization. Head width must match the output width before classification.

Question defaults describe a boolean judgment, best matching choice, or rubric
level. Supply `instructions` for application judgments. Choice IDs remain
separate from human-readable labels. Score rubrics use ordered unique numeric
scores; `expected_score` is their weighted mean, while `grade` identifies the
winning level. Ties select the first option. Native confidence is explicitly
the maximum option probability, with metadata identifying that meaning.

The adapter accepts 2–256 options. The upstream model's established quality is
primarily for at most 20 options. It reports sequential question execution in
metadata. A supplied Core model ID must match the loaded classifier's
`model_id`. The default ID is the GGUF path.

## Head format and export

`JEVH0001` contains an eight-byte magic, little-endian uint32 hidden width and
class count, then little-endian FP32 `mu`, `sd`, row-major `linear.weight` and
`linear.bias`. The class count is exactly 256. Dimensions, exact file length,
finite parameters and positive standard deviations are checked before use.
The head computes `(hidden - mu) / sd`, then the linear projection, followed
by a stable softmax over only the supplied option slots.

```sh
python3 scripts/export_jev_head.py head.pt decision-head.bin
# Or the publisher's non-executable FP32 archive:
python3 scripts/export_jev_head.py decision-head-f32.npz decision-head.bin
```

The exporter requires NumPy; PT input additionally requires PyTorch and uses
`weights_only=True`. NPZ input uses `allow_pickle=False`. The export prints
only its output checksum. Weights are not packaged in this library.

## Build and validation prerequisites

The feature checkout is based on ExLLama `develop` and pins llama.cpp
`d81235049384534c167caea52b85a694f6103d14` (v0.6.0). The pinned header declares
`llama_model_n_embd_out`. Initialize that vendor only after the required Git
metadata/network approval is available:

```sh
git submodule update --init c_src/llama.cpp
```

Required native tools: C++17 compiler, CMake, Erlang headers and the pinned
llama.cpp source. CUDA validation additionally needs the matching CUDA toolkit
and GPU backend build. The Makefile's default macOS build uses Metal. Keep
`deps` and `_build` in the canonical ExLLama checkout with absolute symlinks
from the feature worktree; resolve dependencies using the feature's `mix.exs`.
Set `GENAI_CORE_PATH` to the classifier Core checkout while developing against
its unpublished 0.4 API. Do not resolve dependencies using the historical
Rustler `main` checkout.

```sh
export GENAI_CORE_PATH=/absolute/path/to/genai-core-classifier-checkout
env ASDF_ERLANG_VERSION=28.5 ASDF_ELIXIR_VERSION=1.19.5-otp-28 mix deps.get
env ASDF_ERLANG_VERSION=28.5 ASDF_ELIXIR_VERSION=1.19.5-otp-28 mix test test/ex_llama/classifier_contract_test.exs
make classifier-head-test
python3 scripts/test_export_jev_head.py
```

## Pending live validation

The documented `noizu.server` has two Tesla V100 16 GB GPUs and approximately
504 GiB RAM. No model weights were downloaded during this implementation.
Inspect actual free VRAM before loading. Prefer Q8_0 (~12.67 GB) if runtime and
context fit; Q4_K_M (~7.38 GB) is an alternative with its quantization recorded
in the validation report. Start with 2,048 context and 256-token batches.

The [published GGUF package](https://huggingface.co/ngquocvinh/Jev-Omni-GGUF)
provides its FP32 head and a reference adapter. Its
[manifest](https://huggingface.co/ngquocvinh/Jev-Omni-GGUF/blob/main/reproducibility/manifest.md)
records the source revision and hashes, including bit-for-bit verification
against upstream `head.pt`. Text inference does not require the multimodal
projector.

After vendor/build approval and model provisioning:

```sh
env ASDF_ERLANG_VERSION=28.5 ASDF_ELIXIR_VERSION=1.19.5-otp-28 \
  mix run scripts/validate_jev_classifier.exs \
  /models/Jev-Omni-Q8_0.gguf /models/decision-head.bin /tmp/jev-native.json
```

Run the publisher's reference adapter against the identical GGUF/head and the
same three cases in the script, with pooling `none` and unnormalized
embeddings. Compare choice identity and each probability, recording maximum
absolute probability drift and both runtimes. Native FP32 accumulation and
the reference's BLAS reduction may differ slightly; report observed drift
before choosing an acceptance threshold. Comparing the same quantization
isolates adapter drift; it does not measure BF16-to-quantized model quality.

For the upstream meeting case, the reference and comparison commands are:

```sh
python3 jev_omni_gguf_decide.py --head /models/decision-head-f32.npz \
  --server http://127.0.0.1:8080 \
  --state 'The meeting starts at 10 AM. It is now 9 AM.' \
  --question 'Has the meeting started?' --options Yes No > /tmp/jev-reference-meeting.json
python3 scripts/compare_jev_parity.py /tmp/jev-native.json \
  --reference meeting=/tmp/jev-reference-meeting.json
```

The reference server must already have been built and started with the same
GGUF, `--embedding --pooling none --embd-normalize -1`, modest context and GPU
offload settings. These commands provision nothing and do not launch a service.

The portable C++ head test, seven pure Elixir contract tests and three NPZ
exporter tests ran successfully. The NIF has **not** been compiled against the
vendor, and live model inference/parity have **not** run: vendor initialization
approval was aborted. The ordinary generation/embedding regression suite also
requires that native build and its existing TinyLlama fixture.
