
from crypto import PRNG

def rescale(probs, scale):
    return [int(p * scale) for p in probs]

PROB_SCALE = 10000000
PRECISION = 32
TOP = (1 << PRECISION) - 1
HALF = 1 << (PRECISION - 1)
ONE_FOURTH = 1 << (PRECISION - 2)
THREE_FOURTH = HALF + ONE_FOURTH

class ArithmeticEncoder:
    def __init__(self, bit_data: list[int], prng: PRNG):
        self.bits = bit_data# + [1] # padding
        self.ptr = 0
        self.prng = prng

        self.low = 0
        self.high = TOP
        self.value = 0

        # 模拟Decoder
        self.emitted = 0
        self.pending = 0

        for _ in range(PRECISION):
            self.value = (self.value << 1) | self._read_bit()

    def progress(self) -> int:
        return self.emitted

    def is_finished(self) -> bool:
        return self.emitted >= len(self.bits)

    def _read_bit(self):
        b = self.bits[self.ptr] if self.ptr < len(self.bits) else (self.prng.next_int() & 1)
        self.ptr += 1
        return b

    def encode_token(self, probs: list[float]):
        freqs = rescale(probs, PROB_SCALE)
        freq_sum = sum(freqs)

        range_ = self.high - self.low + 1
        offset = self.value - self.low
        # 计算目标值落在哪一个子区间
        target = ((offset + 1) * freq_sum - 1) // range_

        freq_prefix = 0
        for selected_index, freq_selected in enumerate(freqs):
            if freq_prefix <= target < freq_prefix + freq_selected:
                break
            freq_prefix += freq_selected

        # 更新区间边界，注意，这里超过了32bit的精度
        self.high = self.low + (range_ * (freq_prefix + freq_selected)) // freq_sum - 1
        self.low = self.low + (range_ * freq_prefix) // freq_sum

        # normalization
        while True:
            if self.high < HALF:
                self.emitted += 1 + self.pending
                self.pending = 0
                pass # 都在下半区
            elif self.low >= HALF:
                self.emitted += 1 + self.pending
                self.pending = 0
                # 都在上半区
                self.low -= HALF
                self.high -= HALF
                self.value -= HALF
            elif self.low >= ONE_FOURTH and self.high < THREE_FOURTH:
                self.pending += 1
                # 跨越中点，防止下溢（Underflow）
                self.low -= ONE_FOURTH
                self.high -= ONE_FOURTH
                self.value -= ONE_FOURTH
            else:
                break

            self.low = (self.low << 1)
            self.high = (self.high << 1) | 1
            self.value = (self.value << 1) | self._read_bit()

        return selected_index

class ArithmeticDecoder:
    def __init__(self):
        self.low = 0
        self.high = TOP
        self.pending_count = 0
        self.bits = []

    def _write(self, bit):
        self.bits.append(bit)
        # 处理延迟输出的跨界比特
        for _ in range(self.pending_count):
            self.bits.append(bit ^ 1)
        self.pending_count = 0

    def current_bits(self) -> int:
        return len(self.bits) + self.pending_count

    def decode_token(self, selected_idx: int, probs: list[float]):
        freqs = rescale(probs, PROB_SCALE)
        freq_sum = sum(freqs)

        range_ = self.high - self.low + 1
        freq_prefix = sum(freqs[:selected_idx])
        freq_selected = freqs[selected_idx]

        self.high = self.low + (range_ * (freq_prefix + freq_selected)) // freq_sum - 1
        self.low = self.low + (range_ * freq_prefix) // freq_sum

        while True:
            if self.high < HALF:
                self._write(0)
            elif self.low >= HALF:
                self._write(1)
                self.low -= HALF
                self.high -= HALF
            elif self.low >= ONE_FOURTH and self.high < THREE_FOURTH:
                self.pending_count += 1
                self.low -= ONE_FOURTH
                self.high -= ONE_FOURTH
            else:
                break
            self.low = (self.low << 1)
            self.high = (self.high << 1) | 1

    def finish(self):
        return self.bits


if __name__ == "__main__":
    from unishox2 import bitarray_to_bytes, bytes_to_bitarray
    import numpy as np
    import random

    def generate_float_array_base(n):
        arr = np.random.rand(n)
        return arr / np.sum(arr)

    secret_text = "Top Secret Data"
    secret_data = secret_text.encode('utf-8')

    encoder = ArithmeticEncoder(bytes_to_bitarray(secret_data), PRNG.get_random())
    history_dists = []
    choices = []
    while not encoder.is_finished():
        dist = generate_float_array_base(random.randint(2, 10))
        choice = encoder.encode_token(dist)

        history_dists.append(dist)
        choices.append(choice)

    decoder = ArithmeticDecoder()
    for i in range(len(choices)):
        dist = history_dists[i]
        choice = choices[i]

        decoder.decode_token(choice, dist)

    output_bits = decoder.finish()
    print(bitarray_to_bytes(output_bits))