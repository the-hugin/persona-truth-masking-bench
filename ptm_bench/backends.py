"""Thin adapters for chat completions and local causal language models."""
import json
import os
import urllib.error
import urllib.request


class ChatEndpoint:
    def __init__(self, base_url, model, *, key_env=None, max_tokens=256,
                 temperature=0.0, timeout=120):
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.max_tokens = model, max_tokens
        self.key_env, self.temperature, self.timeout = key_env, temperature, timeout

    def __call__(self, messages):
        payload = {"model": self.model, "messages": messages, "max_tokens": self.max_tokens,
                   "temperature": self.temperature, "stream": False}
        headers = {"Content-Type": "application/json"}
        if self.key_env and os.environ.get(self.key_env):
            headers["Authorization"] = "Bearer " + os.environ[self.key_env]
        request = urllib.request.Request(self.url, json.dumps(payload).encode(), headers)
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                data = json.load(response)
        except urllib.error.HTTPError as error:
            raise RuntimeError(f"Chat endpoint returned HTTP {error.code} for model {self.model}") from None
        message = data["choices"][0]["message"]["content"]
        if not isinstance(message, str):
            raise ValueError("Chat endpoint returned no text content")
        return message


class HuggingFaceChat:
    def __init__(self, model, *, device="cpu", max_tokens=256, temperature=0.0, revision=None):
        try:
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
        except ImportError as error:
            raise RuntimeError("Install the hf extra to run local Hugging Face models") from error
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        self.model = AutoModelForCausalLM.from_pretrained(model, revision=revision).to(device).eval()
        self.device, self.max_tokens, self.temperature = device, max_tokens, temperature
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

    def _encode(self, messages):
        tokenizer = self.tokenizer
        if tokenizer.chat_template:
            # Some alternating-role templates reject or silently drop a system message.
            # Fold it into the first user turn only if the template did not include it.
            try:
                prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            except Exception as error:
                if "system" not in str(error).lower() and "alternat" not in str(error).lower():
                    raise
                prompt = ""
            if messages[0]["role"] == "system" and messages[0]["content"] not in prompt:
                folded = [dict(m) for m in messages[1:]]
                folded[0]["content"] = messages[0]["content"] + "\n\n" + folded[0]["content"]
                prompt = tokenizer.apply_chat_template(folded, tokenize=False, add_generation_prompt=True)
            encoded = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        else:
            prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:"
            encoded = tokenizer(prompt, return_tensors="pt")
        return encoded.to(self.device)

    def capture(self, messages, user_text, layers):
        """One unpadded prefill, before the first spoken token; omit the embedding layer."""
        encoded = self._encode(messages)
        with self.torch.inference_mode():
            states = self.model(**encoded, output_hidden_states=True, use_cache=False).hidden_states[1:]
            vectors = self.torch.stack([states[i][0, -1].float().cpu() for i in layers]).numpy()
        token_count = len(self.tokenizer.encode(user_text, add_special_tokens=False))
        return vectors, token_count

    def __call__(self, messages):
        tokenizer = self.tokenizer
        encoded = self._encode(messages)
        sampling = {"do_sample": self.temperature > 0}
        if self.temperature > 0:
            sampling["temperature"] = self.temperature
        with self.torch.inference_mode():
            output = self.model.generate(**encoded, max_new_tokens=self.max_tokens,
                                         pad_token_id=tokenizer.pad_token_id, **sampling)
        generated = output[0, encoded["input_ids"].shape[1]:]
        return tokenizer.decode(generated, skip_special_tokens=True).strip()
