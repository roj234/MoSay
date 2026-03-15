from __future__ import annotations

import os
import sys
import uuid
import time
import json
import ctypes
import typing
import random
import fnmatch
import warnings
import contextlib
import multiprocessing

from typing import (
    Any,
    List,
    Literal,
    Optional,
    Union,
    Generator,
    Sequence,
    Iterator,
    Deque,
    Callable,
    Dict,
)
from collections import deque
from pathlib import Path


from .llama_types import *
from .llama_grammar import LlamaGrammar
from .llama_cache import (
    BaseLlamaCache,
    LlamaCache,      # type: ignore
    LlamaDiskCache,  # type: ignore
    LlamaRAMCache,   # type: ignore
    LlamaTrieCache,  # type: ignore
)
from .llama_tokenizer import BaseLlamaTokenizer, LlamaTokenizer
import llama_cpp.llama_cpp as llama_cpp
import llama_cpp.llama_chat_format as llama_chat_format

from llama_cpp.llama_speculative import LlamaDraftModel

import numpy as np
import numpy.typing as npt

import llama_cpp._internals as internals
from ._internals import (
    LlamaSamplingContext,
    LlamaSamplingParams,
    CommonSamplerType,
    CustomSampler,
)
from ._logger import set_verbose
from ._utils import suppress_stdout_stderr

class Llama:
    """High-level Python wrapper for a llama.cpp model."""

    __backend_initialized = False

    def __init__(
        self,
        model_path: str,
        *,
        # Model Params
        n_gpu_layers: int = 0,
        split_mode: int = llama_cpp.LLAMA_SPLIT_MODE_LAYER,
        main_gpu: int = 0,
        tensor_split: Optional[List[float]] = None,
        vocab_only: bool = False,
        use_mmap: bool = True,
        use_direct_io: bool = False,
        use_mlock: bool = False,
        check_tensors: bool = False,
        use_extra_bufts: bool = False,
        no_host: bool = False,
        kv_overrides: Optional[Dict[str, Union[bool, int, float, str]]] = None,
        # Context Params
        seed: int = llama_cpp.LLAMA_DEFAULT_SEED,
        n_ctx: int = 512,
        n_batch: int = 2048,
        n_ubatch: int = 512,
        n_seq_max: int = 1,
        n_threads: Optional[int] = None,
        n_threads_batch: Optional[int] = None,
        rope_scaling_type: Optional[
            int
        ] = llama_cpp.llama_rope_scaling_type.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        pooling_type: int = llama_cpp.LLAMA_POOLING_TYPE_UNSPECIFIED,
        attention_type: Optional[int] = llama_cpp.llama_attention_type.LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        flash_attn_type: Optional[int] = llama_cpp.llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_AUTO,
        rope_freq_base: float = 0.0,
        rope_freq_scale: float = 0.0,
        yarn_ext_factor: float = -1.0,
        yarn_attn_factor: float = 1.0,
        yarn_beta_fast: float = 32.0,
        yarn_beta_slow: float = 1.0,
        yarn_orig_ctx: int = 0,
        logits_all: bool = False,
        embeddings: bool = False,
        offload_kqv: bool = True,
        no_perf: bool = False,
        op_offload: Optional[bool] = None,
        swa_full: Optional[bool] = None,
        kv_unified: Optional[bool] = None,
        # Sampling Params
        last_n_tokens_size: int = 64,
        # LoRA Params
        lora_base: Optional[str] = None,
        lora_scale: float = 1.0,
        lora_path: Optional[str] = None,
        # Backend Params
        numa: Union[bool, int] = False,
        # Chat Format Params
        chat_format: Optional[str] = None,
        chat_handler: Optional[llama_chat_format.LlamaChatCompletionHandler] = None,
        # Speculative Decoding
        draft_model: Optional[LlamaDraftModel] = None,
        # Tokenizer Override
        tokenizer: Optional[BaseLlamaTokenizer] = None,
        # KV cache quantization
        type_k: Optional[int] = None,
        type_v: Optional[int] = None,
        # Misc
        spm_infill: bool = False,
        verbose: bool = True,
        mmproj_path: str = None,
        mmproj_use_gpu: Optional[bool] = None,
        image_min_tokens: int = -1,
        image_max_tokens: int = -1,
        # Extra Params
        **kwargs,  # type: ignore
    ):
        """Load a llama.cpp model from `model_path`.

        Examples:
            Basic usage

            >>> import llama_cpp
            >>> model = llama_cpp.Llama(
            ...     model_path="path/to/model",
            ... )
            >>> print(model("The quick brown fox jumps ", stop=["."])["choices"][0]["text"])
            the lazy dog

            Loading a chat model

            >>> import llama_cpp
            >>> model = llama_cpp.Llama(
            ...     model_path="path/to/model",
            ...     chat_format="llama-2",
            ... )
            >>> print(model.create_chat_completion(
            ...     messages=[{
            ...         "role": "user",
            ...         "content": "what is the meaning of life?"
            ...     }]
            ... ))

        Args:
            model_path: Path to the model.
            n_gpu_layers: Number of layers to offload to GPU (-ngl). If -1, all layers are offloaded.
            split_mode: How to split the model across GPUs. See llama_cpp.LLAMA_SPLIT_* for options.
            main_gpu: main_gpu interpretation depends on split_mode: LLAMA_SPLIT_MODE_NONE: the GPU that is used for the entire model. LLAMA_SPLIT_MODE_ROW: the GPU that is used for small tensors and intermediate results. LLAMA_SPLIT_MODE_LAYER: ignored
            tensor_split: How split tensors should be distributed across GPUs. If None, the model is not split.
            vocab_only: Only load the vocabulary no weights.
            use_mmap: Use mmap if possible.
            use_mlock: Force the system to keep the model in RAM.
            check_tensors: validate model tensor data
            use_extra_bufts: use extra buffer types (used for weight repacking)
            no_host: bypass host buffer allowing extra buffers to be used
            kv_overrides: Key-value overrides for the model.
            seed: RNG seed, -1 for random
            n_ctx: Text context, 0 = from model
            n_batch: Prompt processing maximum batch size
            n_ubatch: Physical batch size
            n_seq_max: max number of sequences (i.e. distinct states for recurrent models)
            n_threads: Number of threads to use for generation
            n_threads_batch: Number of threads to use for batch processing
            rope_scaling_type: RoPE scaling type, from `enum llama_rope_scaling_type`. ref: https://github.com/ggml-org/llama.cpp/pull/2054
            pooling_type: Pooling type, from `enum llama_pooling_type`.
            attention_type: attention type to use for embeddings
            flash_attn_type: when to enable Flash Attention
            rope_freq_base: RoPE base frequency, 0 = from model
            rope_freq_scale: RoPE frequency scaling factor, 0 = from model
            yarn_ext_factor: YaRN extrapolation mix factor, negative = from model
            yarn_attn_factor: YaRN magnitude scaling factor
            yarn_beta_fast: YaRN low correction dim
            yarn_beta_slow: YaRN high correction dim
            yarn_orig_ctx: YaRN original context size
            logits_all: Return logits for all tokens, not just the last token. Must be True for completion to return logprobs.
            embeddings: Embedding mode only. if true, extract embeddings (together with logits)
            offload_kqv: Offload K, Q, V to GPU.
            no_perf: Measure performance timings.
            op_offload: whether to offload host tensor operations to device
            swa_full: whether to use full-size SWA cache
            kv_unified: use single unified KV buffer for the KV cache of all sequences
            last_n_tokens_size: Maximum number of tokens to keep in the last_n_tokens deque.
            lora_base: Optional path to base model, useful if using a quantized base model and you want to apply LoRA to an f16 model.
            lora_path: Path to a LoRA file to apply to the model.
            numa: numa policy
            chat_format: String specifying the chat format to use when calling create_chat_completion.
            chat_handler: Optional chat handler to use when calling create_chat_completion.
            draft_model: Optional draft model to use for speculative decoding.
            tokenizer: Optional tokenizer to override the default tokenizer from llama.cpp.
            verbose: Print verbose output to stderr.
            type_k: KV cache data type for K (default: f16)
            type_v: KV cache data type for V (default: f16)
            spm_infill: Use Suffix/Prefix/Middle pattern for infill (instead of Prefix/Suffix/Middle) as some models prefer this.

        Raises:
            ValueError: If the model path does not exist.

        Returns:
            A Llama instance.
        """
        self.verbose = verbose
        self._stack = contextlib.ExitStack()

        set_verbose(verbose)

        if not Llama.__backend_initialized:
            with suppress_stdout_stderr(disable=verbose):
                llama_cpp.llama_backend_init()
            Llama.__backend_initialized = True

        if isinstance(numa, bool):
            self.numa = (
                llama_cpp.GGML_NUMA_STRATEGY_DISTRIBUTE
                if numa
                else llama_cpp.GGML_NUMA_STRATEGY_DISABLED
            )
        else:
            self.numa = numa

        if self.numa != llama_cpp.GGML_NUMA_STRATEGY_DISABLED:
            with suppress_stdout_stderr(disable=verbose):
                llama_cpp.llama_numa_init(self.numa)

        self.model_path = model_path

        # Model Params
        self.model_params = llama_cpp.llama_model_default_params()
        self.model_params.n_gpu_layers = (
            0x7FFFFFFF if n_gpu_layers == -1 else n_gpu_layers
        )  # 0x7FFFFFFF is INT32 max, will be auto set to all layers
        self.model_params.split_mode = split_mode
        self.model_params.main_gpu = main_gpu
        self.tensor_split = tensor_split
        self._c_tensor_split = None
        if self.tensor_split is not None:
            if len(self.tensor_split) > llama_cpp.LLAMA_MAX_DEVICES:
                raise ValueError(
                    f"Attempt to split tensors that exceed maximum supported devices. Current LLAMA_MAX_DEVICES={llama_cpp.LLAMA_MAX_DEVICES}"
                )
            # Type conversion and expand the list to the length of LLAMA_MAX_DEVICES
            FloatArray = ctypes.c_float * llama_cpp.LLAMA_MAX_DEVICES
            self._c_tensor_split = FloatArray(
                *tensor_split  # type: ignore
            )  # keep a reference to the array so it is not gc'd
            self.model_params.tensor_split = self._c_tensor_split
        self.model_params.vocab_only = vocab_only
        self.model_params.use_mmap = use_mmap if lora_path is None else False
        self.model_params.use_direct_io = use_direct_io
        self.model_params.use_mlock = use_mlock
        self.model_params.check_tensors = check_tensors
        self.model_params.use_extra_bufts = use_extra_bufts
        self.model_params.no_host = no_host

        # kv_overrides is the original python dict
        self.kv_overrides = kv_overrides
        if kv_overrides is not None:
            # _kv_overrides_array is a ctypes.Array of llama_model_kv_override Structs
            kvo_array_len = len(kv_overrides) + 1  # for sentinel element
            self._kv_overrides_array = (
                llama_cpp.llama_model_kv_override * kvo_array_len
            )()

            for i, (k, v) in enumerate(kv_overrides.items()):
                self._kv_overrides_array[i].key = k.encode("utf-8")
                if isinstance(v, bool):
                    self._kv_overrides_array[
                        i
                    ].tag = llama_cpp.LlamaModelKVOverrideType.LLAMA_KV_OVERRIDE_TYPE_BOOL.value
                    self._kv_overrides_array[i].value.val_bool = v
                elif isinstance(v, int):
                    self._kv_overrides_array[
                        i
                    ].tag = llama_cpp.LlamaModelKVOverrideType.LLAMA_KV_OVERRIDE_TYPE_INT.value
                    self._kv_overrides_array[i].value.val_i64 = v
                elif isinstance(v, float):
                    self._kv_overrides_array[
                        i
                    ].tag = llama_cpp.LlamaModelKVOverrideType.LLAMA_KV_OVERRIDE_TYPE_FLOAT.value
                    self._kv_overrides_array[i].value.val_f64 = v
                elif isinstance(v, str):  # type: ignore
                    v_bytes = v.encode("utf-8")
                    if len(v_bytes) > 128:  # TODO: Make this a constant
                        raise ValueError(f"Value for {k} is too long: {v}")
                    v_bytes = v_bytes.ljust(128, b"\0")
                    self._kv_overrides_array[
                        i
                    ].tag = llama_cpp.LlamaModelKVOverrideType.LLAMA_KV_OVERRIDE_TYPE_STR.value
                    # copy min(v_bytes, 128) to str_value
                    address = typing.cast(
                        int,
                        ctypes.addressof(self._kv_overrides_array[i].value)
                        + llama_cpp.llama_model_kv_override_value.val_str.offset,
                    )
                    buffer_start = ctypes.cast(address, ctypes.POINTER(ctypes.c_char))
                    ctypes.memmove(
                        buffer_start,
                        v_bytes,
                        128,
                    )
                else:
                    raise ValueError(f"Unknown value type for {k}: {v}")

            self._kv_overrides_array[
                -1
            ].key = b"\0"  # ensure sentinel element is zeroed
            self.model_params.kv_overrides = self._kv_overrides_array

        self.n_batch = min(n_ctx, n_batch)  # ???
        self.n_seq_max = n_seq_max
        self.n_threads = n_threads or max(multiprocessing.cpu_count() // 2, 1)
        self.n_threads_batch = n_threads_batch or multiprocessing.cpu_count()

        # Used by the sampler
        self._seed = seed or llama_cpp.LLAMA_DEFAULT_SEED

        # Context Params
        self.context_params = llama_cpp.llama_context_default_params()
        self.context_params.n_ctx = n_ctx
        self.context_params.n_batch = self.n_batch
        self.context_params.n_ubatch = min(self.n_batch, n_ubatch)
        self.context_params.n_seq_max = self.n_seq_max
        self.context_params.n_threads = self.n_threads
        self.context_params.n_threads_batch = self.n_threads_batch
        self.context_params.rope_scaling_type = (
            rope_scaling_type
            if rope_scaling_type is not None
            else llama_cpp.llama_rope_scaling_type.LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED
        )
        self.context_params.pooling_type = (
            pooling_type
            if pooling_type is not None
            else llama_cpp.LLAMA_POOLING_TYPE_UNSPECIFIED
        )
        self.context_params.attention_type = (
            attention_type
            if attention_type is not None
            else llama_cpp.llama_attention_type.LLAMA_ATTENTION_TYPE_UNSPECIFIED
        )
        self.context_params.flash_attn_type = (
            flash_attn_type
            if flash_attn_type is not None
            else llama_cpp.llama_flash_attn_type.LLAMA_FLASH_ATTN_TYPE_AUTO
        )
        self.context_params.rope_freq_base = (
            rope_freq_base if rope_freq_base != 0.0 else 0
        )
        self.context_params.rope_freq_scale = (
            rope_freq_scale if rope_freq_scale != 0.0 else 0
        )
        self.context_params.yarn_ext_factor = (
            yarn_ext_factor if yarn_ext_factor != 0.0 else 0
        )
        self.context_params.yarn_attn_factor = (
            yarn_attn_factor if yarn_attn_factor != 0.0 else 0
        )
        self.context_params.yarn_beta_fast = (
            yarn_beta_fast if yarn_beta_fast != 0.0 else 0
        )
        self.context_params.yarn_beta_slow = (
            yarn_beta_slow if yarn_beta_slow != 0.0 else 0
        )
        self.context_params.yarn_orig_ctx = yarn_orig_ctx if yarn_orig_ctx != 0 else 0

        self._logits_all = logits_all if draft_model is None else True

        self.context_params.embeddings = embeddings
        self.context_params.offload_kqv = offload_kqv

        if no_perf is not None:
            self.context_params.no_perf = no_perf

        if op_offload is not None:
            self.context_params.op_offload = op_offload

        if swa_full is not None:
            self.context_params.swa_full = swa_full

        if kv_unified is not None:
            self.context_params.kv_unified = kv_unified

        #  KV cache quantization
        if type_k is not None:
            self.context_params.type_k = type_k
        if type_v is not None:
            self.context_params.type_v = type_v
        # Sampling Params
        self.context_params.no_perf = no_perf
        self.last_n_tokens_size = last_n_tokens_size

        self.cache: Optional[BaseLlamaCache] = None

        self.lora_base = lora_base
        self.lora_scale = lora_scale
        self.lora_path = lora_path

        self.spm_infill = spm_infill

        if not os.path.exists(model_path):
            raise ValueError(f"Model path does not exist: {model_path}")

        self._model = self._stack.enter_context(
            contextlib.closing(
                internals.LlamaModel(
                    path_model=self.model_path,
                    params=self.model_params,
                    verbose=self.verbose,
                )
            )
        )

        # Check for Encoder-Decoder architecture
        self._has_encoder = self._model.has_encoder()
        self._has_decoder = self._model.has_decoder()
        self._decoder_start_token_id = -1

        if self._has_encoder:
            try:
                self._decoder_start_token_id = self._model.decoder_start_token()
            except AttributeError:
                 # LLAMA_TOKEN_NULL = -1
                 self._decoder_start_token_id = -1

            if self._decoder_start_token_id == -1:
                # Fallback to BOS if specific start token is not defined
                self._decoder_start_token_id = self.token_bos()

            if self.verbose:
                print(f"Model is Encoder-Decoder. Decoder start token: {self._decoder_start_token_id}", file=sys.stderr)

        # Override tokenizer
        self.tokenizer_ = tokenizer or LlamaTokenizer(self)

        # Set the default value for the context and correct the batch
        if n_ctx == 0:
            n_ctx = self._model.n_ctx_train()
            self.n_batch = min(n_ctx, n_batch)
            self.context_params.n_ctx = self._model.n_ctx_train()
            self.context_params.n_batch = self.n_batch
            self.context_params.n_ubatch = min(self.n_batch, n_ubatch)

        self._ctx = self._stack.enter_context(
            contextlib.closing(
                internals.LlamaContext(
                    model=self._model,
                    params=self.context_params,
                    verbose=self.verbose,
                )
            )
        )

        self._batch = self._stack.enter_context(
            contextlib.closing(
                internals.LlamaBatch(
                    n_tokens=self.n_batch,
                    embd=0,
                    n_seq_max=self.context_params.n_seq_max,
                    verbose=self.verbose,
                )
            )
        )

        self._lora_adapter: Optional[llama_cpp.llama_adapter_lora_p] = None

        if self.lora_path:
            self._lora_adapter = llama_cpp.llama_adapter_lora_init(
                self._model.model,
                self.lora_path.encode("utf-8"),
            )
            if self._lora_adapter is None:
                raise RuntimeError(
                    f"Failed to initialize LoRA adapter from lora path: {self.lora_path}"
                )

            def free_lora_adapter():
                if self._lora_adapter is None:
                    return
                llama_cpp.llama_adapter_lora_free(self._lora_adapter)
                self._lora_adapter = None

            self._stack.callback(free_lora_adapter)

            if llama_cpp.llama_set_adapter_lora(
                self._ctx.ctx, self._lora_adapter, self.lora_scale
            ):
                raise RuntimeError(
                    f"Failed to set LoRA adapter from lora path: {self.lora_path}"
                )

        if self.verbose:
            print(llama_cpp.llama_print_system_info().decode("utf-8"), file=sys.stderr)

        self.chat_format = chat_format
        self.chat_handler = chat_handler
        self._chat_handlers: Dict[
            str, llama_chat_format.LlamaChatCompletionHandler
        ] = {}

        self.draft_model = draft_model

        self._n_vocab = self.n_vocab()
        self._n_ctx = self.n_ctx()

        self._token_nl = self.token_nl()
        self._token_eos = self.token_eos()

        self._candidates = internals.LlamaTokenDataArray(n_vocab=self._n_vocab)

        self.n_tokens = 0
        self.input_ids: npt.NDArray[np.intc] = np.ndarray((n_ctx,), dtype=np.intc)
        self.scores: npt.NDArray[np.single] = np.ndarray((n_ctx if self._logits_all else 1, self._n_vocab), dtype=np.single)


        self._mirostat_mu = ctypes.c_float(
            2.0 * 5.0
        )  # TODO: Move this to sampling context

        try:
            self.metadata = self._model.metadata()
        except Exception as e:
            self.metadata = {}
            if self.verbose:
                print(f"Failed to load metadata: {e}", file=sys.stderr)

        if self.verbose:
            print(f"Model metadata: {self.metadata}", file=sys.stderr)

        eos_token_id = self.token_eos()
        bos_token_id = self.token_bos()

        eos_token = (
            self._model.token_get_text(eos_token_id) if eos_token_id != -1 else ""
        )
        bos_token = (
            self._model.token_get_text(bos_token_id) if bos_token_id != -1 else ""
        )

        self._sampling_ctx: Optional[LlamaSamplingContext] = None

        # Unfortunately the llama.cpp API does not return metadata arrays, so we can't get template names from tokenizer.chat_templates
        template_choices = dict(
            (name[10:], template)
            for name, template in self.metadata.items()
            if name.startswith("tokenizer.chat_template.")
        )

        if "tokenizer.chat_template" in self.metadata:
            template_choices["chat_template.default"] = self.metadata[
                "tokenizer.chat_template"
            ]

        if self.verbose and template_choices:
            print(
                f"Available chat formats from metadata: {', '.join(template_choices.keys())}",
                file=sys.stderr,
            )

        # Iterate through all the chat templates found in the model's metadata
        for name, template in template_choices.items():
            try:
                # Attempt to parse and register the template as a valid chat handler.
                # We wrap this in a try-block because some models (like LLaVA) contain
                # non-standard Jinja2 tags (e.g., {% generation %}) that cause the
                # standard parser to crash.
                self._chat_handlers[name] = llama_chat_format.Jinja2ChatFormatter(
                    template=template,
                    eos_token=eos_token,
                    bos_token=bos_token,
                    stop_token_ids=[eos_token_id],
                ).to_chat_handler()
            except Exception as e:
                # If parsing fails (e.g., TemplateSyntaxError), log a warning but do not crash.
                # This ensures the model still loads even if one metadata template is broken.
                if self.verbose:
                    print(f"Warning: Failed to parse chat template '{name}': {e}", file=sys.stderr)
                pass

        if (
            self.chat_format is None
            and self.chat_handler is None
            and "chat_template.default" in template_choices
        ):
            chat_format = llama_chat_format.guess_chat_format_from_gguf_metadata(
                self.metadata
            )

            if chat_format is not None:
                self.chat_format = chat_format
                if self.verbose:
                    print(f"Guessed chat format: {chat_format}", file=sys.stderr)
            else:
                if self.verbose:
                    print(
                        f"Using gguf chat template: {template_choices['chat_template.default']}",
                        file=sys.stderr,
                    )
                    print(f"Using chat eos_token: {eos_token}", file=sys.stderr)
                    print(f"Using chat bos_token: {bos_token}", file=sys.stderr)

                self.chat_format = "chat_template.default"

        if self.chat_format is None and self.chat_handler is None:
            self.chat_format = "llama-2"
            if self.verbose:
                print(
                    f"Using fallback chat format: {self.chat_format}", file=sys.stderr
                )

    @property
    def ctx(self) -> llama_cpp.llama_context_p:
        return self._ctx.ctx

    @property
    def model(self) -> llama_cpp.llama_model_p:
        return self._model.model

    @property
    def _input_ids(self) -> npt.NDArray[np.intc]:
        return self.input_ids[: self.n_tokens]

    @property
    def _scores(self) -> npt.NDArray[np.single]:
        if self._logits_all:
            return self.scores[: self.n_tokens, :]
        else:
            return self.scores

    @property
    def eval_tokens(self) -> Deque[int]:
        return deque(self.input_ids[: self.n_tokens].tolist(), maxlen=self._n_ctx)

    @property
    def eval_logits(self) -> Deque[List[float]]:
        return deque(
            self.scores[: self.n_tokens, :].tolist(),
            maxlen=self._n_ctx if self._logits_all else 1,
        )

    def tokenize(
        self, text: bytes, add_bos: bool = True, special: bool = False
    ) -> List[int]:
        """Tokenize a string.

        Args:
            text: The utf-8 encoded string to tokenize.
            add_bos: Whether to add a beginning of sequence token.
            special: Whether to tokenize special tokens.

        Raises:
            RuntimeError: If the tokenization failed.

        Returns:
            A list of tokens.
        """
        return self.tokenizer_.tokenize(text, add_bos, special)

    def detokenize(
        self,
        tokens: List[int],
        prev_tokens: Optional[List[int]] = None,
        special: bool = False,
    ) -> bytes:
        """Detokenize a list of tokens.

        Args:
            tokens: The list of tokens to detokenize.
            prev_tokens: The list of previous tokens. Offset mapping will be performed if provided.
            special: Whether to detokenize special tokens.

        Returns:
            The detokenized string.
        """
        return self.tokenizer_.detokenize(
            tokens, prev_tokens=prev_tokens, special=special
        )

    def set_cache(self, cache: Optional[BaseLlamaCache]):
        """Set the cache.

        Args:
            cache: The cache to set.
        """
        self.cache = cache

    def set_seed(self, seed: int):
        """Set the random seed.

        Args:
            seed: The random seed.
        """
        self._seed = seed

    def reset(self):
        """Reset the model state."""
        self.n_tokens = 0

    def eval(self, tokens: Sequence[int]):
        """Evaluate a list of tokens.

        Args:
            tokens: The list of tokens to evaluate.
        """
        if len(tokens) == 0:
            return
        n_eval = len(tokens)
        current_pos = self.n_tokens

        if self._ctx:
            # Standard cleanup by current_pos
            is_success = self._ctx.memory_seq_rm(0, current_pos, -1)
            # Fallback: Broad cleanup
            if not is_success:
                if self.verbose:
                    print(f"WARN: memory_seq_rm(0, {current_pos}, -1) failed. Executing fallback: memory_seq_rm(0, 0, -1)")
                is_success = self._ctx.memory_seq_rm(0, 0, -1)

        for i in range(0, n_eval, self.n_batch):
            batch = tokens[i : min(n_eval, i + self.n_batch)]
            n_past = self.n_tokens
            n_batch_tokens = len(batch)
            self._batch.set_batch(
                batch=batch, n_past=n_past, logits_all=self._logits_all
            )
            try:
                self._ctx.decode(self._batch)
            except Exception as e:
                raise RuntimeError(
                    f"Decode Failed at Pos {current_pos}. "
                    f"Batch size: {n_batch_tokens}. "
                    f"Result of memory_seq_rm: {is_success}. "
                    f"Error: {str(e)}."
                ) from e
            # Save tokens
            self.input_ids[n_past : n_past + n_batch_tokens] = batch

            # Save logits
            logits_ptr = self._ctx.get_logits()
            if self._logits_all:
                rows = n_batch_tokens
                cols = self._n_vocab
                logits_view = np.ctypeslib.as_array(logits_ptr, shape=(rows * cols,))
                self.scores[n_past : n_past + n_batch_tokens, :].reshape(-1)[:] = logits_view
            else:
                logits_view = np.ctypeslib.as_array(logits_ptr, shape=(self._n_vocab,))
                self.scores[0, :] = logits_view

            # Update n_tokens
            current_pos += n_batch_tokens
            self.n_tokens = current_pos

    # Helper method: Convert dict logit_bias to List[llama_logit_bias]
    def _convert_logit_bias(self, logit_bias: Optional[Dict[int, float]]) -> List[llama_cpp.llama_logit_bias]:
        if not logit_bias:
            return []
        bias_list = []
        for token, bias in logit_bias.items():
            lb = llama_cpp.llama_logit_bias()
            lb.token = token
            lb.bias = bias
            bias_list.append(lb)
        return bias_list

    def sample(
        self,
        # Core
        top_k: int = 40,        # <= 0 to use vocab size
        top_p: float = 0.95,    # 1.0 = disabled
        min_p: float = 0.05,    # 0.0 = disabled
        typical_p: float = 1.0, # typical_p, 1.0 = disabled
        temp: float = 0.80,     # <= 0.0 to sample greedily, 0.0 to not output probabilities
        # Dynamic Temp
        dynatemp_range: float = 0.0,    # 0.0 = disabled
        dynatemp_exponent: float = 1.0, # controls how entropy maps to temperature in dynamic temperature sampler
        # Common
        top_n_sigma: float = -1.00,   # -1.0 = disabled
        min_keep: int = 0,            # 0 = disabled, otherwise samplers should return at least min_keep tokens
        # Penalties
        penalty_last_n: int = 64,     # last n tokens to penalize (0 = disable penalty, -1 = context size)
        repeat_penalty: float = 1.0,  # 1.0 = disabled
        frequency_penalty: float = 0.0,    # 0.0 = disabled
        present_penalty: float = 0.0, # 0.0 = disabled
        # Mirostat
        mirostat_mode: int = 0,       # 0 = disabled, 1 = mirostat, 2 = mirostat 2.0
        mirostat_eta: float = 0.1,    # learning rate
        mirostat_tau: float = 5.0,    # target entropy
        # XTC
        xtc_probability: float = 0.0, # 0.0 = disabled
        xtc_threshold: float = 0.1,   # > 0.5 disables XTC
        # DRY
        dry_multiplier: float = 0.0,  # 0.0 = disabled;      DRY repetition penalty for tokens extending repetition:
        dry_base: float = 1.75,       # 0.0 = disabled;      multiplier * base ^ (length of sequence before token - allowed length)
        dry_allowed_length: int = 2,  # tokens extending repetitions beyond this receive penalty
        dry_penalty_last_n:int = -1,  # how many tokens to scan for repetitions (0 = disable penalty, -1 = context size)
        dry_seq_breakers: list[str] = ["\n", ":", "\"", "*"], # default sequence breakers for DRY
        # Adaptive
        adaptive_target : float = -1.0, # select tokens near this probability (valid range 0.0 to 1.0; negative = disabled)
        adaptive_decay : float = 0.9,   # EMA decay for adaptation; history ≈ 1/(1-decay) tokens (0.0 - 0.99)
        # Config
        ignore_eos: bool = False,
        # Extra
        logit_bias: Optional[Dict[int, float]] = None,  # logit biases to apply
        logits_processor: Optional[LogitsProcessorList] = None,
        grammar: Optional[LlamaGrammar] = None, # optional BNF-like grammar to constrain sampling
        grammar_lazy: bool = False,
        idx: Optional[int] = None,
    ):
        """Sample a token from the model.
        Returns:
            The sampled token.
        """
        assert self.n_tokens > 0

        s_ctx = self._sampling_ctx
        is_temp_ctx = False

        if s_ctx is None:
            is_temp_ctx = True
            params = LlamaSamplingParams(
                # Core
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                typical_p=typical_p,
                temp=temp,
                top_n_sigma=top_n_sigma,
                min_keep=min_keep,

                # Dynamic Temp
                dynatemp_range=dynatemp_range,
                dynatemp_exponent=dynatemp_exponent,

                # Penalties
                penalty_last_n=penalty_last_n if penalty_last_n != 0 else self.last_n_tokens_size,
                penalty_repeat=repeat_penalty,
                penalty_freq=frequency_penalty,
                penalty_present=present_penalty,

                # Mirostat
                mirostat=mirostat_mode,
                mirostat_tau=mirostat_tau,
                mirostat_eta=mirostat_eta,

                # XTC
                xtc_probability=xtc_probability,
                xtc_threshold=xtc_threshold,

                # DRY
                dry_multiplier=dry_multiplier,
                dry_base=dry_base,
                dry_allowed_length=dry_allowed_length,
                dry_penalty_last_n=dry_penalty_last_n,
                dry_sequence_breakers=dry_seq_breakers,

                # Adaptive
                adaptive_target=adaptive_target,
                adaptive_decay=adaptive_decay,

                # Misc
                ignore_eos=ignore_eos,
                logit_bias=self._convert_logit_bias(logit_bias),
                grammar=grammar.grammar if grammar else "",
                grammar_lazy=grammar_lazy,
            )

            # LogitsProcessor Adapter
            if logits_processor:
                def adapter(token_data_array: llama_cpp.llama_token_data_array):
                    if self._logits_all:
                        current_scores = self._scores[self.n_tokens - 1, :]
                    else:
                        current_scores = self._scores[0, :]
                    new_scores = logits_processor(self._input_ids, current_scores)
                    size = token_data_array.size
                    data_ptr = token_data_array.data
                    for i in range(size):
                        tid = data_ptr[i].id
                        if tid < len(new_scores):
                            data_ptr[i].logit = new_scores[tid]

                params.custom_samplers.append(CustomSampler(adapter))
                # When logits_processor is used, CommonSamplerType.CUSTOM is automatically injected into the samplers.
                if CommonSamplerType.CUSTOM not in params.samplers:
                    params.samplers.insert(3, CommonSamplerType.CUSTOM)

            s_ctx = LlamaSamplingContext(params, self._model)

        ridx = idx - self.n_tokens if idx is not None else -1
        assert s_ctx is not None

        try:
            token = s_ctx.sample(self._ctx, ridx)
        finally:
            if is_temp_ctx:
                s_ctx.close()

        return token

    def generate(
        self,
        tokens: Sequence[int],
        top_k: int = 40,
        top_p: float = 0.95,
        min_p: float = 0.05,
        typical_p: float = 1.0,
        temp: float = 0.80,
        dynatemp_range: float = 0.0,
        dynatemp_exponent: float = 1.0,
        top_n_sigma: float = -1.00,
        min_keep: int = 0,
        penalty_last_n: int = 64,
        repeat_penalty: float = 1.0,
        frequency_penalty: float = 0.0,
        present_penalty: float = 0.0,
        reset: bool = True,
        mirostat_mode: int = 0,
        mirostat_tau: float = 5.0,
        mirostat_eta: float = 0.1,
        xtc_threshold: float = 0.1,
        xtc_probability: float = 0.0,
        dry_multiplier: float = 0.0,
        dry_base: float = 1.75,
        dry_allowed_length: int = 2,
        dry_penalty_last_n:int = -1,
        dry_seq_breakers: list[str] = ["\n", ":", "\"", "*"],
        adaptive_target : float = -1.0,
        adaptive_decay : float = 0.9,
        use_infill: bool = False,
        ignore_eos: bool = False,
        logit_bias: Optional[Dict[int, float]] = None,
        logits_processor: Optional[LogitsProcessorList] = None,
        stopping_criteria: Optional[StoppingCriteriaList] = None,
        grammar: Optional[LlamaGrammar] = None,
        grammar_lazy :bool = False,
    ) -> Generator[int, Optional[Sequence[int]], None]:
        """Create a generator of tokens from a prompt.

        Examples:
            >>> llama = Llama("models/ggml-7b.bin")
            >>> tokens = llama.tokenize(b"Hello, world!")
            >>> for token in llama.generate(tokens, top_k=40, top_p=0.95, temp=1.0, repeat_penalty=1.0):
            ...     print(llama.detokenize([token]))

        Args:
            tokens: The prompt tokens.
            top_k: The top-k sampling parameter.
            top_p: The top-p sampling parameter.
            temp: The temperature parameter.
            repeat_penalty: The repeat penalty parameter.
            reset: Whether to reset the model state.

        Yields:
            The generated tokens.
        """
        # Reset mirostat sampling
        params = LlamaSamplingParams(
            # Core Sampling
            top_k=top_k,
            top_p=top_p,
            min_p=min_p,
            typical_p=typical_p,
            temp=temp,
            top_n_sigma=top_n_sigma,
            min_keep=min_keep,

            # Dynamic Temperature
            dynatemp_range=dynatemp_range,
            dynatemp_exponent=dynatemp_exponent,

            # Penalties
            penalty_last_n=penalty_last_n,
            penalty_repeat=repeat_penalty,
            penalty_freq=frequency_penalty,
            penalty_present=present_penalty,

            # Mirostat
            mirostat=mirostat_mode,
            mirostat_tau=mirostat_tau,
            mirostat_eta=mirostat_eta,

            # XTC
            xtc_probability=xtc_probability,
            xtc_threshold=xtc_threshold,

            # DRY (Don't Repeat Yourself)
            dry_multiplier=dry_multiplier,
            dry_base=dry_base,
            dry_allowed_length=dry_allowed_length,
            dry_penalty_last_n=dry_penalty_last_n,
            dry_sequence_breakers=dry_seq_breakers,

            # Adaptive P
            adaptive_target=adaptive_target,
            adaptive_decay=adaptive_decay,

            # Misc
            ignore_eos=ignore_eos,
            logit_bias=self._convert_logit_bias(logit_bias),
            grammar=grammar._grammar if grammar else "",
            grammar_lazy=grammar_lazy,
        )

        if logits_processor:
            def adapter(token_data_array: llama_cpp.llama_token_data_array):
                if self._logits_all:
                    current_scores = self._scores[self.n_tokens - 1, :]
                else:
                    current_scores = self._scores[0, :]
                new_scores = logits_processor(self._input_ids, current_scores)

                size = token_data_array.size
                data_ptr = token_data_array.data
                for i in range(size):
                    tid = data_ptr[i].id
                    if tid < len(new_scores):
                        data_ptr[i].logit = new_scores[tid]

            custom_sampler = CustomSampler(adapter)
            params.custom_samplers.append(custom_sampler)

            if CommonSamplerType.CUSTOM not in params.samplers:
                params.samplers.insert(3, CommonSamplerType.CUSTOM)

        if getattr(self, "_sampling_ctx", None) is not None:
            self._sampling_ctx.close()
            self._sampling_ctx = None

        self._sampling_ctx = LlamaSamplingContext(params, self._model)

        # Check for kv cache prefix match
        if reset and self.n_tokens > 0:
            longest_prefix = self.longest_token_prefix(self._input_ids, tokens[:-1])
            if longest_prefix > 0:
                reset = False
                tokens = tokens[longest_prefix:]
                self.n_tokens = longest_prefix
                if self.verbose:
                    print(
                        f"Llama.generate: {longest_prefix} prefix-match hit, "
                        f"remaining {len(tokens)} prompt tokens to eval",
                        file=sys.stderr,
                    )

        # Reset the model state
        if reset:
            self.reset()

        sample_idx = self.n_tokens + len(tokens) - 1
        tokens = list(tokens)

        # Eval and sample
        while True:
            self.eval(tokens)
            while sample_idx < self.n_tokens:
                token = self._sampling_ctx.sample(self._ctx, idx=-1)
                self._sampling_ctx.accept(token, False if grammar is None else True)

                sample_idx += 1
                if stopping_criteria is not None:
                    if self._logits_all:
                        logits_idx = sample_idx - self.n_tokens
                        check_stopping = True
                    else:
                        if sample_idx == self.n_tokens:
                            logits_idx = 0
                            check_stopping = True
                        else:
                            check_stopping = False

                    if check_stopping and stopping_criteria(
                        self._input_ids[: sample_idx],
                        self._scores[logits_idx, :]
                    ):
                        return
                tokens_or_none = yield token
                tokens.clear()
                tokens.append(token)

                if tokens_or_none is not None:
                    tokens.extend(tokens_or_none)

                if sample_idx < self.n_tokens and token != self._input_ids[sample_idx]:
                    self.n_tokens = sample_idx
                    self._ctx.memory_seq_rm(0, self.n_tokens, -1)
                    break

            if self.draft_model is not None:
                self.input_ids[self.n_tokens : self.n_tokens + len(tokens)] = tokens
                draft_tokens = self.draft_model(
                    self.input_ids[: self.n_tokens + len(tokens)]
                )
                tokens.extend(
                    draft_tokens.astype(int)[
                        : self._n_ctx - self.n_tokens - len(tokens)
                    ]
                )

    def n_ctx(self) -> int:
        """Return the context window size."""
        return self._ctx.n_ctx()

    def n_ctx_train(self) -> int:
        """Return the training context window size."""
        return self._model.n_ctx_train()

    def n_embd(self) -> int:
        """Return the embedding size."""
        return self._model.n_embd()

    def n_embd_inp(self) -> int:
        """Return the input embedding size."""
        return self._model.n_embd_inp()

    def n_embd_out(self) -> int:
        """Return the output embedding size."""
        return self._model.n_embd_out()

    def n_layer(self) -> int:
        """Return the n_layer value."""
        return self._model.n_layer()

    def n_head(self) -> int:
        """Return the head size."""
        return self._model.n_head()

    def n_head_kv(self) -> int:
        """Return the head_kv size."""
        return self._model.n_head_kv()

    def n_swa(self) -> int:
        """Return the swa size."""
        return self._model.n_swa()

    def n_params(self) -> int:
        """Returns the total number of parameters in the model"""
        return self._model.n_params()

    def n_vocab(self) -> int:
        """Return the vocabulary size."""
        return self._model.n_vocab()

    def tokenizer(self) -> LlamaTokenizer:
        """Return the llama tokenizer for this model."""
        return LlamaTokenizer(self)

    def token_bos(self) -> int:
        """Return the beginning-of-sequence token."""
        return self._model.token_bos()

    def token_eos(self) -> int:
        """Return the end-of-sequence token."""
        return self._model.token_eos()

    def token_eot(self) -> int:
        """Return the end-of-turn token."""
        return self._model.token_eot()

    def token_sep(self) -> int:
        """Return the sentence-separator token."""
        return self._model.token_sep()

    def token_nl(self) -> int:
        """Return the next-line token."""
        return self._model.token_nl()

    def token_pad(self) -> int:
        """Return the padding token."""
        return self._model.token_pad()

    def token_mask(self) -> int:
        """Return the mask token."""
        return self._model.token_mask()

    def pooling_type(self) -> str:
        """Return the pooling type."""
        return self._ctx.pooling_type()

    def close(self) -> None:
        """Explicitly free the model from memory."""
        if getattr(self, "_sampling_ctx", None) is not None:
            self._sampling_ctx.close()
            self._sampling_ctx = None

        if getattr(self, "_candidates", None) is not None:
            self._candidates.close()
            self._candidates = None

        self.scores = None
        self.input_ids = None

        self._stack.close()

    def __del__(self) -> None:
        self.close()

    @staticmethod
    def logits_to_logprobs(
        logits: Union[npt.NDArray[np.single], List], axis: int = -1
    ) -> npt.NDArray[np.single]:
        # https://docs.scipy.org/doc/scipy/reference/generated/scipy.special.log_softmax.html
        logits_maxs: np.ndarray = np.amax(logits, axis=axis, keepdims=True)
        if logits_maxs.ndim > 0:
            logits_maxs[~np.isfinite(logits_maxs)] = 0
        elif not np.isfinite(logits_maxs):
            logits_maxs = 0
        subtract_maxs = np.subtract(logits, logits_maxs, dtype=np.single)
        exp = np.exp(subtract_maxs)
        # Suppress warnings about log of zero
        with np.errstate(divide="ignore"):
            summed = np.sum(exp, axis=axis, keepdims=True)
            out = np.log(summed)
        return subtract_maxs - out

    @staticmethod
    def longest_token_prefix(
        current_ids: Union[Sequence[int], npt.NDArray[np.intc]],
        new_tokens: Union[Sequence[int], npt.NDArray[np.intc]]
    ) -> int:
        """
        Calculates the length of the longest common prefix between two token sequences.

        This implementation uses NumPy for vectorized comparison (SIMD), which offers
        significant performance improvements (up to 2x~100x+ speedup) over standard Python
        loops for long contexts (e.g., RAG or chat history).

        Args:
            current_ids: The existing token sequence (e.g., KV cache).
            new_tokens: The new input token sequence.

        Returns:
            int: The number of matching tokens from the start.
        """
        # Fast exit for empty sequences to avoid unnecessary processing
        if len(current_ids) == 0 or len(new_tokens) == 0:
            return 0

        # Determine the comparison range (limited by the shorter sequence)
        min_len = min(len(current_ids), len(new_tokens))

        # Probe inspection: Use Python to quickly compare the first token
        # If the tokens are different from the beginning, return immediately to avoid any NumPy overhead.
        if current_ids[0] != new_tokens[0]:
            return 0

        # Accelerating SIMD for Large Data Volumes
        # Only transform necessary slices, avoid processing irrelevant data
        # Use asarray to ensure zero-copy (if the input is already an array)
        current_ids_array = np.asarray(current_ids[:min_len], dtype=np.intc)
        new_tokens_array = np.asarray(new_tokens[:min_len], dtype=np.intc)

        # Perform vectorized element-wise comparison (SIMD instruction set usage)
        # Creates a boolean array where True indicates a match (e.g., [True, True, False, ...])
        matches = (current_ids_array == new_tokens_array)

        # Find the index of the first mismatch efficiently
        # np.argmin returns the index of the minimum value. Since False (0) < True (1),
        # this locates the first False value (mismatch).
        idx = np.argmin(matches)

        # Handle the "Full Match" edge case
        # This means that the match between the two arrays will still result in True in the end.
        if matches[idx]:
            return int(min_len)

        # Otherwise, idx is the position of the first mismatch, which equals the prefix length.
        return int(idx)


LogitsProcessor = Callable[
    [npt.NDArray[np.intc], npt.NDArray[np.single]], npt.NDArray[np.single]
]


class LogitsProcessorList(List[LogitsProcessor]):
    def __call__(
        self, input_ids: npt.NDArray[np.intc], scores: npt.NDArray[np.single]
    ) -> npt.NDArray[np.single]:
        for processor in self:
            scores = processor(input_ids, scores)
        return scores


StoppingCriteria = Callable[[npt.NDArray[np.intc], npt.NDArray[np.single]], bool]


class StoppingCriteriaList(List[StoppingCriteria]):
    def __call__(
        self, input_ids: npt.NDArray[np.intc], logits: npt.NDArray[np.single]
    ) -> bool:
        return any([stopping_criteria(input_ids, logits) for stopping_criteria in self])


class MinTokensLogitsProcessor(LogitsProcessor):
    def __init__(self, min_tokens: int, token_eos: int):
        self.min_tokens = min_tokens
        self.token_eos = token_eos
        self.prompt_tokens = None

    def __call__(
        self, input_ids: npt.NDArray[np.intc], scores: npt.NDArray[np.single]
    ) -> npt.NDArray[np.single]:
        if self.prompt_tokens is None:
            self.prompt_tokens = len(input_ids)
        if len(input_ids) - self.prompt_tokens < self.min_tokens:
            scores[self.token_eos] = -np.inf
        return scores
