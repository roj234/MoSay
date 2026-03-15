
import os
import hashlib
import struct

from unishox2 import bytes_to_bitarray, bitarray_to_bytes

class PRNG:
    @staticmethod
    def get_instance(password: str, prompt: str) -> "PRNG":
        """
        根据是否提供密码返回 PRNG 实例。若无密码，则基于 Prompt 生成用于确定性过程的低强度流。
        """
        return PRNG(b"", prompt.encode("utf-8"), 1) if not password else PRNG(password.encode('utf-8'), prompt.encode("utf-8"))

    @staticmethod
    def get_random() -> "PRNG":
        """
        获取一个完全随机的PRNG （用于数据流结束后的随机生成）
        """
        password = os.urandom(16)
        salt = os.urandom(16)
        return PRNG(password, salt, 1)

    def __init__(self, password: bytes, salt: bytes, iterations: int = 100000):
        """
        初始化PRNG
        :param password: 用户输入的密码
        :param salt: 加密盐（推荐16字节以上）
        :param iterations: PBKDF2迭代次数
        """
        self.salt = salt
        self.seed = hashlib.pbkdf2_hmac(
            'sha256',
            password,
            self.salt,
            iterations,
            dklen=32
        )

        self.reset()

    def reset(self):
        """
        恢复到初始状态
        """
        self.buffer = b""
        self.block_counter = 0
        self.nonce = b""

    def _next_block(self):
        """
        基于当前种子和计数器生成下一个哈希块
        """
        data = self.seed + self.nonce + struct.pack(">Q", self.block_counter)
        self.buffer = hashlib.sha256(data).digest()
        self.block_counter += 1
        self._ptr = 0

    def _get_bytes(self, n: int) -> bytes:
        """从随机流中获取指定字节"""
        result = b""
        while len(result) < n:
            if not self.buffer or self._ptr >= len(self.buffer):
                self._next_block()

            chunk_size = min(len(self.buffer) - self._ptr, n - len(result))
            result += self.buffer[self._ptr : self._ptr + chunk_size]
            self._ptr += chunk_size
        return result

    def next_int(self) -> int:
        """生成一个 uint32 (0 到 2^32-1)"""
        return struct.unpack('>I', self._get_bytes(4))[0]

    def next_range(self, start: int, stop: int) -> int:
        """生成 [start, stop) 范围内的随机整数"""
        range_size = stop - start
        if range_size <= 0:
            return start
        # 使用拒绝采样法防止取模偏差
        limit = (2**32 // range_size) * range_size
        while True:
            val = self.next_int()
            if val < limit:
                return start + (val % range_size)

    def mask_bits(self, data_bits: list[int], nonce_bytes: int = 1) -> list[int]:
        nonce = os.urandom(nonce_bytes)
        self.reset()
        self.nonce = nonce

        keystream = bytes_to_bitarray(self._get_bytes((len(data_bits) + 7) // 8))

        encrypted_bits = [b ^ k for b, k in zip(data_bits, keystream)]

        return bytes_to_bitarray(nonce) + encrypted_bits

    def unmask_bits(self, data_bits: list[int], nonce_bytes: int = 1) -> list[int]:
        nonce = bitarray_to_bytes(data_bits[0:nonce_bytes*8])
        self.reset()
        self.nonce = nonce

        keystream = bytes_to_bitarray(self._get_bytes((len(data_bits) + 7) // 8))

        data_bits = data_bits[nonce_bytes*8:]
        encrypted_bits = [b ^ k for b, k in zip(data_bits, keystream)]

        return encrypted_bits