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

def progress(current: int, total: int, task_name: str, force_done: bool = False):
    global progress_start
    if progress_start == 0 and force_done:
        return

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

    if current >= total or force_done:
        progress_start = 0
        print(" - Done!")


class Base6400:
    def __init__(self, model_path: str, n_ctx: int = 4096, use_gpu: bool = False, **kwargs):
        # TODO 事实上我们需要一种硬件无关的确定浮点算法
        self.model = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            verbose=False,
            n_gpu_layers=-1 if use_gpu else 0,
            flash_attn_type=1 if use_gpu else 0,
            **kwargs
        )

        self.eos_token_id = self.model.token_eos()
        self.st_before = self.model.tokenize("<|im_start|>system\n".encode("utf-8"), special=True)
        self.st_after = self.model.tokenize("<|im_end|>\n".encode("utf-8"), special=True)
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
        self.system_prompt = ""

        self.abort = False

    def apply_chat_template(self, prompt: str) -> List[int]:
        if self.system_prompt:
            return [*self.st_before, *self.model.tokenize(self.system_prompt.encode("utf-8")), *self.st_after, *self.before, *self.model.tokenize(prompt.encode("utf-8")), *self.after]
        return [*self.before, *self.model.tokenize(prompt.encode("utf-8")), *self.after]

    def sample(self, logits: np.ndarray[np.float32], min_p: float, temperature: float = 1.0) -> Tuple[np.ndarray[np.int32], np.ndarray[np.float32], float]:
        """
        自适应采样(Min-P)
        """

        if self.ban_crlf:
            logits[self.forbid_tokens] = -1e9

        if temperature != 1.0:
            logits /= temperature

        # softmax
        probs = np.exp(logits - np.max(logits))
        probs_sum = np.sum(probs)

        # 先用mask做Min_P，由于给的直接是exp后的值，最大值几乎就是1
        mask = probs >= min_p
        valid_indices = np.where(mask)[0]
        valid_probs = probs[mask]

        # 再排序，这让这个方法快了900%，剩下的100%是减少了np.max和除法
        sorted_order = np.argsort(valid_probs)[::-1]

        return valid_indices[sorted_order], valid_probs[sorted_order], probs_sum

    def encode(self, prompt: str, bits: List[int], min_p: float, max_length: int = 9999, padding_generator: PRNG = None) -> Dict[str, any]:
        model = self.model
        prompt_tokens = self.apply_chat_template(prompt)

        model.reset()
        model.eval(prompt_tokens)

        # 困惑度计算
        sum_log_probs = 0.0
        token_generated = 0
        max_generated = min(max_length, model.n_ctx() - len(prompt_tokens) - 1)

        # 暂时不知道怎么处理Encoder结束，就随机放一些bits好了，应该不会有超过8bpt的情况吧，那也太概率了
        if padding_generator:
            bits += bytes_to_bitarray(padding_generator._get_bytes(max_generated))

        rc = Encoder(bits)
        prev_progress = 0
        prev_token = b""
        prev_candidates = []

        task_name = "编码"
        progress(0, len(bits), task_name)

        stop_reason = 'finished'

        while not rc.is_finished():
            if token_generated == max_generated:
                stop_reason = 'length'
                break

            if self.abort:
                self.abort = False
                stop_reason = 'abort'
                break

            logits = model._scores[0, :]
            candidates, probs, probs_sum = self.sample(logits, min_p)
            # 重整化的概率分布（以使和接近PROB_SCALE）
            norm_probs = probs / sum(probs)

            if len(candidates) > 1:
                selected_index = rc.encode_token(norm_probs)
                selected_token = candidates[selected_index]

                # 获取该 token 的原始预测概率用于计算PPL
                selected_prob = probs[selected_index]

                progress(rc.progress(), len(bits), task_name)
            else:
                selected_index = 0
                selected_token = candidates[0]
                selected_prob = probs[0]

            if selected_token == self.eos_token_id:
                stop_reason = 'eog'
                break

            model.eval([selected_token])
            ch = model.detokenize([selected_token])
            token_generated += 1
            task_name = (f"编码 ({token_generated} tokens)")

            # PPL = exp(-1/N * sum(log(P_i)))
            sum_log_probs += math.log(max(selected_prob / probs_sum, 1e-12))
            ppl = math.exp(-sum_log_probs / token_generated)

            check_token = model.tokenize(prev_token + ch)
            last_token = check_token[-1] if len(check_token) > 1 else -1
            found_merges_token = prev_token and last_token != selected_token
            if found_merges_token:
                a = prev_token.decode('utf-8', 'replace')
                b = ch.decode('utf-8', 'ignore')
                # 不打印，但仍然提示生成了Merges token
                if a and b:
                    print(f"\n[!] Selected Merges #{last_token if last_token >= 0 else check_token[0]} = ({a} + {b}).")
                    if check_token[0] in prev_candidates:
                        print(f"[!] and WILL fail ({model.detokenize([check_token[0]]).decode('utf-8', 'replace')} was in prev candidates)")
                        stop_reason = 'merges'
                        break

            prev_candidates = candidates
            prev_token = ch

            yield {
                'token': ch,
                'progress': rc.progress(),
                'total': token_generated,
                'merges': found_merges_token,
                'ppl': ppl,

                'candidates': candidates,
                'probs': norm_probs,
                'selected_index': selected_index,
            }

        progress(rc.progress(), len(bits), task_name, True)
        yield { 'stop_reason': stop_reason }


    def decode(self, prompt: str, input: str, min_p: float) -> Tuple[List[int], int]:
        """
        文本解码（数据提取）
        """
        model = self.model
        input_bytes = input.encode("utf-8")
        input_tokens = model.tokenize(input_bytes)
        prompt_tokens = self.apply_chat_template(prompt)

        model.reset()
        model.eval(prompt_tokens)

        rc = Decoder()
        prev_token = b""

        task_name = "解码"
        progress(0, len(input_tokens), task_name)

        i = 0
        # 不用range因为input_tokens会更改
        while i < len(input_tokens):
            if self.abort:
                self.abort = False
                break

            logits = model._scores[0, :]
            candidates, probs, _ = self.sample(logits, min_p)

            selected_token = input_tokens[i]
            candidates = list(candidates)

            try:
                selected_index = candidates.index(selected_token)
            except ValueError as err:
                print(f"\n[!] Misalign at #{i}", end="")

                start = len(model.detokenize(input_tokens[:i]))
                end = len(model.detokenize(input_tokens[:i+1]))
                token_length = end - start
                remain_length = len(input_bytes) - start

                matched = False
                for j in range(remain_length-1):
                    tokens = model.tokenize(input_bytes[start:start+j+1])
                    if len(tokens) == 1 and tokens[0] in candidates:
                        matched = True

                        rest_tokens = model.tokenize(input_bytes[start+j+1:])
                        print(f" - Fixed: {selected_token} ({input_bytes[start:start+token_length].decode('utf-8', 'replace')}) -> {tokens + rest_tokens[:1]} ({input_bytes[start:start+j+1].decode('utf-8', 'replace')} + {model.detokenize(rest_tokens[:1]).decode('utf-8', 'replace')})")

                        selected_token = tokens[0]
                        selected_index = candidates.index(selected_token)

                        input_tokens = input_tokens[:i] + tokens + rest_tokens
                        break

                if not matched:
                    print(" - No matches found")
                    break

            if len(candidates) > 1:
                norm_probs = probs / sum(probs)

                rc.decode_token(selected_index, norm_probs)
                task_name = f"解码 ({rc.current_bits()} bits)"

            model.eval([selected_token])
            prev_token = model.detokenize([selected_token])
            i += 1
            progress(i, len(input_tokens), task_name)

        progress(i, len(input_tokens), task_name, True)
        return rc.finish(), len(input_tokens)
