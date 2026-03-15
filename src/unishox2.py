import ctypes
import os
import sys
from typing import List, Tuple
import lzma

def load_unishox2_lib():
    lib_names = [
        'unishox2',                # Common shorthand
        'libunishox2.so',           # Linux
        'libunishox2.dylib',        # macOS
        'unishox2.dll',             # Windows
        'libunishox2'               # Possible alternative
    ]

    lib = None
    for name in lib_names:
        try:
            lib = ctypes.CDLL(os.path.dirname(__file__)+"/"+name)
            break
        except OSError:
            continue

    if lib is None:
        for name in lib_names:
            try:
                lib = ctypes.CDLL(name)
                break
            except OSError:
                continue
    if lib is None:
        raise OSError("Could not load Unishox2 library. Tried: " + ", ".join(lib_names))

    from ctypes import c_char_p, c_int, c_ubyte, c_bool, POINTER

    lib.unishox2_compress.argtypes = [
        c_char_p, c_int, c_char_p, c_int, # in, len, out
        POINTER(c_ubyte),           # usx_hcodes
        POINTER(c_ubyte),           # usx_hcode_lens
        POINTER(c_char_p),          # usx_freq_seq
        POINTER(c_char_p),          # usx_templates
        c_bool
    ]
    lib.unishox2_compress.restype = c_int

    lib.unishox2_decompress.argtypes = [
        c_char_p, c_int, c_char_p, c_int, # in, len, out
        POINTER(c_ubyte),           # usx_hcodes
        POINTER(c_ubyte),           # usx_hcode_lens
        POINTER(c_char_p),          # usx_freq_seq
        POINTER(c_char_p)           # usx_templates
    ]
    lib.unishox2_decompress.restype = c_int
    return lib

lib = load_unishox2_lib()

# 默认的哈夫曼编码就很好了
HCODES_DEFAULT = (ctypes.c_ubyte * 5)(0x00, 0x40, 0x80, 0xC0, 0xE0)
HCODE_LENS_DEFAULT = (ctypes.c_ubyte * 5)(2, 2, 2, 3, 3)

FREQUENT_URL = (ctypes.c_char_p * 6)(
    b"https://", b"www.", b".com", b"http://", b".org", b".net"
)
FREQUENT_ENGLISH = (ctypes.c_char_p * 6)(
    b" the ", b" and ", b"tion", b" with", b"ing", b"ment"
)

FREQUENT_0 = (ctypes.c_char_p * 6)(
    b"https://mp.weixin.qq.com/s/",
    b"https://pan.baidu.com/s/",
    b"https://huggingface.co/",
    b"https://civitai.com/",
    b"https://x.com/",
    b"?pwd=",
)
# 这个主要用partial match
FREQUENT_1 = (ctypes.c_char_p * 6)(
    b"wikipedia.org/",
    b".github.io/",
    b"v2ex.com/t/",
    b"https://",
    b"lanzou",
    b"\x00RESERVED"
)
FREQUENT_2 = (ctypes.c_char_p * 6)(
    b"magnet:?xt=urn:btih:",
    b"magnet:?xt=urn:btmh:",
    b"magnet:?xt=urn:sha1:",
    b"thunder://",
    b"ed2k://",
    b"torrent"
)
# 你妈的，别以后倒闭了，这些字符串一旦发布可就不能变更了
FREQUENT_3 = (ctypes.c_char_p * 6)(
    b"https://www.bilibili.com/video/",
    b"https://pan.quark.cn/s/",
    b"https://123pan.com/s/",
    b"https://github.com/",
    b"\x00RESERVED",
    b"\x00RESERVED",
)

FREQUENT_SEQ_LIST = (
    (FREQUENT_URL, 0, 0, 0),
    (FREQUENT_ENGLISH, 0, 0, 1),
    (FREQUENT_0, 0, 1, 0),
    (FREQUENT_1, 0, 1, 1),
    (FREQUENT_2, 1, 0, 0),
    (FREQUENT_3, 1, 0, 1),
    #(FREQUENT_4, 1, 1, 0),
    # LZMA2
)

# 模式，效果不大
# [f为小写字母, F为大写字母] / 数字
# [o, t, r] 为1-3比特的数字
# 其它 as-is
TEMPLATE_DEFAULT = (ctypes.c_char_p * 5)(
    b"tfff-of-tfTtf:rf:rf.fffZ", b"tfff-of-tf", b"(fff) fff-ffff", b"tf:rf:rf", 0
)

def int_to_vli(value: int) -> bytes:
    """
    将整数转换为变长整数(VLI)格式

    Args:
        value: 要转换的非负整数

    Returns:
        bytes: VLI编码的字节序列
    """
    if value < 0:
        raise ValueError("Value must be non-negative")

    res = bytearray()
    while value >= 0x80:
        res.append((value & 0x7f) | 0x80)
        value >>= 7
    res.append(value)
    return bytes(res)

def vli_to_int(vli_bytes: bytes) -> Tuple[int, int]:
    """
    将变长整数(VLI)字节转换回整数

    Args:
        vli_bytes: VLI编码的字节序列

    Returns:
        tuple: (解码后的整数, 消耗的字节数)
    """
    value = 0
    for i, b in enumerate(vli_bytes):
        value |= (b & 0x7f) << (7 * i)
        if not (b & 0x80):
            return value, i + 1
    return value, len(vli_bytes)

def bytes_to_bitarray(data: bytes) -> List[int]:
    """
    将字节序列转换为位数组

    Args:
        data: 输入字节序列

    Returns:
        list: 位数组 (0/1组成的列表)
    """
    return [(byte >> i) & 1 for byte in data for i in range(7, -1, -1)]

def bitarray_to_bytes(bit_array: List[int]) -> bytes:
    """
    将位数组转换回字节序列

    Args:
        bit_array: 位数组 (0/1组成的列表)

    Returns:
        bytes: 解码后的字节序列

    Raises:
        ValueError: 如果位数组长度不是8的倍数
    """
    #if len(bit_array) % 8 != 0:
    #    raise ValueError("位数组长度必须是8的倍数")

    res = bytearray()
    for i in range(0, len(bit_array) // 8 * 8, 8):
        byte = 0
        for j in range(8):
            byte = (byte << 1) | bit_array[i+j]
        res.append(byte)
    return bytes(res)


lzma_filters = [{
    'id': lzma.FILTER_LZMA1,
    'preset': 9,
    'dict_size': 65536
}]

def bits_compress(data: bytes) -> List[int]:
    """
    将字节序列转换为位数组，尝试压缩数据

    Args:
        data: 输入字节序列

    Returns:
        list: 位数组 (0/1组成的列表)，结构为:
              [标志位:1] + [预置字典:3] + [数据]
    """

    data_length = len(data)
    if data_length > 65535:
        raise ValueError("不支持加密这么大的数据")

    algorithms = [{
        'prefix': [0],
        'size': len(data),
        'compress': lambda: data
    }]

    if len(data) < 4096:
        best_flag, best_freq, us_size, out_buf = try_unishox2(data, data_length)
        def unishox2_compress():
            # 传入负数让unishox2生成EOF Marker
            # 低2bit是填充位的个数
            compressed_size = lib.unishox2_compress(
                data, data_length, out_buf, -len(out_buf),
                HCODES_DEFAULT, HCODE_LENS_DEFAULT,
                best_freq[0], TEMPLATE_DEFAULT,
                best_flag
            ) // 4
            return out_buf[:compressed_size]

        if best_freq:
            algorithms.append({
                'prefix': [1] + list(best_freq[1:]),
                'size': us_size,
                'compress': unishox2_compress
            })

    if len(data) > 128:
        lzma_data = lzma.compress(data, format=lzma.FORMAT_RAW, filters=lzma_filters)

        algorithms.append({
            'prefix': [1, 1, 1, 1],
            'size': len(lzma_data),
            'compress': lambda: lzma_data
        })

    best_size = float('inf')
    best_algo = None
    for algo in algorithms:
        real_size = algo['size'] + len(algo['prefix']) / 8
        if real_size < best_size:
            best_size = real_size
            best_algo = algo

    return best_algo['prefix'] + bytes_to_bitarray(best_algo['compress']())


def try_unishox2(data, data_length):
    # Calculate output buffer size
    out_buf_size = int((data_length + 8) * 1.5)
    out_buf = ctypes.create_string_buffer(out_buf_size)

    best_freq = None
    best_size = data_length
    best_flag = False

    for frequentSequence in FREQUENT_SEQ_LIST:
        for flag in (False, True):
            compressed_size = lib.unishox2_compress(
                data, data_length, out_buf, -out_buf_size,
                HCODES_DEFAULT, HCODE_LENS_DEFAULT,
                frequentSequence[0], TEMPLATE_DEFAULT,
                flag
            ) // 4

            if compressed_size < best_size:
                best_size = compressed_size
                best_freq = frequentSequence
                best_flag = flag

            if compressed_size < 0:
                raise RuntimeError("Compression failed with error code: " + str(compressed_size))

    return best_flag, best_freq, best_size, out_buf


def bits_decompress(bit_array: List[int]) -> bytes:
    """
    将压缩的位数组转换为字节序列

    Args:
        bit_array: 位数组 (0/1组成的列表)

    Returns:
        bytes: 解码后的字节序列

    Raises:
        ValueError: 如果位数组格式无效
        RuntimeError: 如果解压缩失败
    """

    # 提取标志位
    compressed = bit_array[0]
    i = 1
    if compressed:
        slot = bit_array[1] * 4 + bit_array[2] * 2 + bit_array[3]
        # LZMA2
        freq = None if slot == 7 else FREQUENT_SEQ_LIST[slot][0]
        i = 4

    data = bitarray_to_bytes(bit_array[i:])

    if not compressed:
        return data

    if freq is None:
        return lzma.decompress(data, format=lzma.FORMAT_RAW, filters=lzma_filters)

    else:
        compressed_len = len(data)
        # Create output buffer (+1 for safety)
        out_buf = ctypes.create_string_buffer(4096)

        size = lib.unishox2_decompress(
            data, compressed_len, out_buf, 4096,
            HCODES_DEFAULT, HCODE_LENS_DEFAULT,
            freq, TEMPLATE_DEFAULT
        )

        if size < 0:
            raise RuntimeError("Decompress failed with error: " + str(size))

        return out_buf[:size]

# 保留原始字符串转换函数
def str_compress(s: str) -> list:
    """
    将字符串转换为位数组（UTF-8编码）

    Args:
        s: 输入字符串

    Returns:
        list: 位数组 (0/1组成的列表)
    """
    return bits_compress(s.encode('UTF-8'))

def str_decompress(bit_array: list) -> str:
    """
    将位数组转换回字符串（UTF-8编码）

    Args:
        bit_array: 位数组 (0/1组成的列表)

    Returns:
        str: 解码后的字符串
    """
    return bits_decompress(bit_array).decode('UTF-8', "ignore")

if __name__ == "__main__":
    original = "Hello next generation of text watermark"
    orig_len = len(original.encode('UTF-8'))

    compressed = str_compress(original)
    print(f"Original: {original}")
    print(f"Compressed (saved {orig_len*8 - len(compressed)} bits): {''.join(str(i) for i in compressed)}")

    # Decompress
    decompressed = str_decompress(compressed)
    print(f"Decompressed: {decompressed}")
    print(f"Match: {original == decompressed}")