
import argparse
import json
import math

from unishox2 import str_compress, str_decompress
from btoa import Base6400
from crypto import PRNG
from visual import colorize_token

def server_generate(params, mode, request_handler):
	prng = PRNG.get_instance(params["password"], params["prompt"])
	min_p = params.get("min_p", 0.05)
	nonce_bytes = params.get("iv_size", 2 if params["password"] else 1)
	model.ban_crlf = params.get("ban_crlf", False)
	model.system_prompt = params.get("system_prompt", "")
	show_extra_data = params.get("debug", False)

	if mode == "embed":
		compressed_data = str_compress(params["input"])
		encrypted_data = prng.mask_bits(compressed_data, nonce_bytes)

		max_len = params.get("max_length", 9999)
		data_filler = None if params.get("early_stop", True) else PRNG.get_random()

		request_handler.send_response(200)
		request_handler.send_header('Content-Type', 'text/event-stream')
		request_handler.send_header('Access-Control-Allow-Origin', '*')
		request_handler.end_headers()

		try:
			tokens = bytearray()
			encode_count = 0

			for data in model.encode(params["prompt"], encrypted_data, min_p, max_len, data_filler):
				if 'stop_reason' in data:
					break
				tokens_generated = data['total']
				encode_count = data['progress']
				json_data = {
					'bits': data['progress'],
					'completion_tokens': data['total'],
					'progress': data['progress'] / len(encrypted_data),
					'ppl': data['ppl']
				}

				# Object of type bool is not JSON serializable ??
				if 'merges' in data:
					json_data['merges'] = bool(data['merges'])

				tokens += data['token']
				try:
					json_data['text'] = tokens.decode("utf-8")
					tokens = bytearray()
				except:
					continue

				if show_extra_data:
					candidates = data['candidates']
					probs = data['probs']
					selected_index = data['selected_index']

					json_data['color'] = colorize_token(probs, selected_index, mode='perplexity')
					if len(candidates) > 1:
						json_data['candidates'] = {
							model.model.detokenize([token]).decode("utf-8", "replace"):
								float(probs[i]) for i, token in enumerate(candidates)
						}

				message = f"data: {json.dumps(json_data, ensure_ascii=False)}\n\n"
				request_handler.wfile.write(message.encode('utf-8'))
				request_handler.wfile.flush()

			json_data = {
				'stop_reason': data['stop_reason'] + f" {encode_count}/{len(encrypted_data)}"
			}
			message = f"data: {json.dumps(json_data, ensure_ascii=False)}\n\n"

				# 4. 写入二进制数据并立即刷新缓冲区 (flush)
			request_handler.wfile.write(message.encode('utf-8'))
			request_handler.wfile.flush()
		except (ConnectionResetError, BrokenPipeError):
			print("客户端断开了连接")

	else:
		encrypted_data, tokens = model.decode(params["prompt"], params["input"], min_p)
		compressed_data = prng.unmask_bits(encrypted_data, nonce_bytes)
		return {
			"text": str_decompress(compressed_data),
			"completion_tokens": tokens,
			"stop_reason": "finished"
		}

if __name__ == "__main__":
	parser = argparse.ArgumentParser(description="文本嵌入系统")
	parser.add_argument("mode", type=str, choices=["encode", "decode", "serve"])
	parser.add_argument("--model-path", type=str, default="models/Qwen3.5-0.8B-Q4_K_M.gguf")
	parser.add_argument("--prompt", type=str, default="写一个一两千字的故事，不要换行。")
	parser.add_argument("--password", type=str)
	parser.add_argument("--min_p", type=float, default=0.05)
	parser.add_argument("--data", type=str, default="There are some secrets in this text.")
	parser.add_argument("--host", type=str, default="localhost")
	parser.add_argument("--port", type=int, default=8088)
	parser.add_argument("--ctx", type=int, default=2048)

	args = parser.parse_args()

	model = Base6400(args.model_path, args.ctx)

	if args.mode == "serve":
		import server
		from server import serve

		server.args = args
		server.model = model
		server.generate = server_generate
		serve(args, model)

	min_p = args.min_p
	# prompt (public or private)
	passpharse = args.prompt #"介绍一下Wifi发展历史"
	# embedded data (public)
	data = args.data
	# password (private)
	password = args.password
	# Pseudo Random Number Generator
	prng = PRNG.get_instance(password, passpharse)
	# Nonce bytes, set to zero to get determinate result in CLI
	nonce_bytes = 0

	if args.mode == "encode":
		compressed_data = str_compress(data)
		encrypted_data = prng.mask_bits(compressed_data, nonce_bytes)

		text = bytearray()
		for data in model.encode(passpharse, encrypted_data, min_p):
			if 'stop_reason' in data:
				break

			text += data['token']
			encode_count = data['progress']
			generated_count = data['total']
			ppl = data['ppl']

		result = text.decode("utf-8")
		print(f"encoded text ({data['stop_reason']}, {encode_count/generated_count:.2f} BPT, PPL={ppl:.4f}):\n{result}")
	else:
		result = data

	decoded_data, t = model.decode(passpharse, result, min_p)
	decrypted_data = prng.unmask_bits(decoded_data, nonce_bytes)
	print(f"result={str_decompress(decrypted_data)}")