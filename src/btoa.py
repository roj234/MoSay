# 系统库
import time
import math
from typing import List, Dict, Tuple, Generator
# 依赖
import numpy as np
from llama_cpp import Llama

from crypto import PRNG
from entropy import ArithmeticEncoder as Encoder, ArithmeticDecoder as Decoder
from unishox2 import bytes_to_bitarray

try:
    from llama_cpp._ggml import libggml
    libggml.ggml_backend_load("ggml-cpu-sse42.dll".encode("utf-8"))
except:
    print("未能加载 ggml-cpu-sse42.dll; 模型可能加载失败")
    print("Use at your own risk")


progress_start = 0

def progress(current: int, total: int, task_name: str):
    global progress_start
    if current == 0:
        progress_start = time.time()

    # 计算总位数（用于对齐）
    digits = int(math.log10(total)) + 1
    # 格式化数字 (e.g. "  5/100")
    progress = f"{current:>{digits}}/{total}"
    # 显示耗时
    deltatime = time.time() - progress_start
    # 使用 \r 覆盖行首内容
    print(f"\r{task_name} {progress} | {deltatime:.1f}s", end="", flush=True)

    if current >= total:
        print(" - Done!")


class Base6400:
    def __init__(self, model_path: str, n_ctx: int = 4096, logits_all: bool = False, **kwargs):
        # TODO 事实上我们需要一种硬件无关的确定浮点算法
        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            verbose=False,
            n_gpu_layers=0,
            logits_all=logits_all,
            flash_attn_type=0, # 禁用flash attn
            **kwargs
        )

        # 在需要时开启，仅先分配内存
        self.model._logits_all = False

        self.eos_token_id = self.model.token_eos()
        self.before = self.model.tokenize("<|im_start|>user\n".encode("utf-8"), special=True)
        self.after = self.model.tokenize("<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n".encode("utf-8"), special=True)

        crlf_tokens = list()
        text = "\n"
        while True:
            tokens = self.model.tokenize(text.encode("utf-8"))
            if len(tokens) > 1:
                break
            text += "\n"
            crlf_tokens.append(tokens[0])
        self.forbid_tokens = np.array(crlf_tokens)
        self.ban_crlf = False

        self.abort = False

    def apply_chat_template(self, prompt: str) -> List[int]:
        return [*self.before, *self.model.tokenize(prompt.encode("utf-8")), *self.after]

    def sample(self, logits: List[float], min_p: float) -> Tuple[List[int], List[float]]:
        """
        自适应采样(Min-P)
        """

        if self.ban_crlf:
            logits[self.forbid_tokens] = 0 # or -float("inf") ?

        #scale = 1 << 16
        #logits = np.round(logits * scale) / scale

        # softmax
        probs = np.exp(logits - np.max(logits))
        probs /= np.sum(probs)

        # 排序
        sorted_indices = np.argsort(probs)[::-1]
        sorted_probs = probs[sorted_indices]

        # min_p
        max_prob = sorted_probs[0]
        threshold = max_prob * min_p
        valid_count = np.sum(sorted_probs >= threshold)

        return sorted_indices[:valid_count], probs

    def consistent_filter(self, candidates: List[int], probs: List[float], prev_ch: bytes) -> Tuple[List[int], List[float]]:
        model = self.model
        usable_indices = []
        usable_probs = []

        for token in candidates:
            ch = model.detokenize([token])

            # 不是特殊token，不是被禁用的token
            if len(ch) and len(model.tokenize(ch)) == 1:
                # 防止被merges规则合并
                if model.tokenize(prev_ch + ch)[-1] == token:
                    usable_indices.append(int(token))
                    usable_probs.append(probs[token])

        return usable_indices, usable_probs

    def encode(self, prompt: str, bits: List[int], min_p: float, max_length: int = 9999, dont_stop: PRNG = None) -> Dict[str, any]:
        model = self.model
        prompt_tokens = self.apply_chat_template(prompt)

        model.reset()
        model.eval(prompt_tokens)

        token_generated = 0
        max_generated = min(max_length, model.n_ctx() - len(prompt_tokens) - 1)

        # 暂时不知道怎么处理Encoder结束，就随机放一些bits好了，应该不会有超过8bpt的情况吧，那也太概率了
        if dont_stop:
            bits += bytes_to_bitarray(dont_stop._get_bytes(max_generated))

        rc = Encoder(bits)
        prev_progress = 0
        prev_token = b""

        task_name = "编码"
        progress(0, len(bits), task_name)

        while not rc.is_finished() and token_generated < max_generated:
            if self.abort:
                self.abort = False
                break

            logits = model._scores[0, :]
            candidates, probs = self.sample(logits, min_p)

            selected_token = candidates[0]
            if selected_token == self.eos_token_id:
                break

            usable_indices, usable_probs = self.consistent_filter(candidates, probs, prev_token)
            if len(usable_indices) > 1:
                # 归一化可用词概率
                p_sum = sum(usable_probs)
                norm_probs = [p / p_sum for p in usable_probs]

                rel_idx = rc.encode_token(norm_probs)
                selected_token = usable_indices[rel_idx]

                progress(rc.progress(), len(bits), task_name)
            else:
                for token in candidates:
                    selected_token = token
                    ch = model.detokenize([selected_token])
                    if model.tokenize(prev_token + ch)[-1] == selected_token:
                        break
                    print("\nWarning: uncommon postfix!")

            model.eval([selected_token])
            token_generated += 1
            prev_token = model.detokenize([selected_token])
            task_name = (f"编码 ({token_generated} tokens)")
            yield {
                'token': prev_token,
                'progress': rc.progress(),
                'total': token_generated
            }


    def decode(self, prompt: str, input: str, min_p: float) -> Tuple[List[int], int]:
        """
        文本解码（数据提取）
        """
        model = self.model
        input_tokens = model.tokenize(input.encode("utf-8"))
        prompt_tokens = self.apply_chat_template(prompt)

        model.reset()
        model.eval(prompt_tokens)

        rc = Decoder()
        prev_token = b""

        task_name = "解码"
        progress(0, len(input_tokens), task_name)

        for i in range(len(input_tokens)):
            if self.abort:
                self.abort = False
                break

            logits = model._scores[0, :]
            candidates, probs = self.sample(logits, min_p)

            selected_token = input_tokens[i]

            usable_indices, usable_probs = self.consistent_filter(candidates, probs, prev_token)
            if len(usable_indices) > 1:
                p_sum = sum(usable_probs)
                norm_probs = [p / p_sum for p in usable_probs]

                selected_index = usable_indices.index(selected_token)
                rc.decode_token(selected_index, norm_probs)
                task_name = f"解码 ({rc.current_bits()} bits)"

            model.eval([selected_token])
            prev_token = model.detokenize([selected_token])
            progress(i + 1, len(input_tokens), task_name)

        return rc.finish(), len(input_tokens)

    def decode_batch(self, prompt: str, input_str: str, min_p: float) -> Tuple[List[int], int]:
        """
        批量化解码（并行加速版）
        利用大模型的 Prefill 阶段特性，一次性获取所有 Token 的 Logits 矩阵，
        暂时无法使用
        """
        model = self.model
        input_tokens = model.tokenize(input_str.encode("utf-8"), add_bos=False)
        prompt_tokens = self.apply_chat_template(prompt)

        # Prefill
        self.model._logits_all = True
        model.reset()
        model.eval(prompt_tokens + input_tokens)
        self.model._logits_all = False

        start_idx = len(prompt_tokens) - 1

        rc = Decoder()
        prev_token = b""

        for i in range(len(input_tokens)):
            if self.abort:
                self.abort = False
                break

            logits = model._scores[start_idx + i, :]
            candidates, probs = self.sample(logits, min_p)

            selected_token = input_tokens[i]

            usable_indices, usable_probs = self.consistent_filter(candidates, probs, prev_token)
            if len(usable_indices) > 1:
                p_sum = sum(usable_probs)
                norm_probs = [p / p_sum for p in usable_probs]

                selected_index = usable_indices.index(selected_token)
                rc.decode_token(selected_index, norm_probs)

            prev_token = model.detokenize([selected_token])

        return rc.finish(), len(input_tokens)
