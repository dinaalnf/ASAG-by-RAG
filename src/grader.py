"""Prompt (Lampiran B pada laporan) dan pemanggilan LLM."""
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .data import LABEL_3

NAMA_LLM = "Qwen/Qwen2.5-3B-Instruct"


def susun_prompt(jawaban, soal=None, rujukan=None, contoh=None):
    """contoh: daftar (jawaban siswa, label). Kolom yang kosong tidak ditulis."""
    baris = ["Peran: Anda adalah penilai ahli jawaban siswa pada pelajaran sains."]
    if soal:
        baris.append(f"Pertanyaan: {soal}")
    if rujukan:
        baris.append(f"Jawaban rujukan: {rujukan}")
    if contoh:
        baris.append("Contoh jawaban lain beserta penilaian dari penilai acuan:\n" + "\n".join(f"- {j} => {l}" for j, l in contoh))
    baris += [
        f"Jawaban siswa yang dinilai: {jawaban}",
        "Pilih satu label: correct (parafrasa lengkap dan benar dari jawaban rujukan), contradictory (bertentangan dengan "
        "jawaban rujukan), atau incorrect (sebagian benar, tidak relevan, atau di luar domain).",
        "Keluarkan hanya label, tanpa penjelasan.",
    ]
    return "\n".join(baris)


class Penilai:
    def __init__(self, nama=NAMA_LLM):
        self.tok = AutoTokenizer.from_pretrained(nama, padding_side="left")
        self.llm = AutoModelForCausalLM.from_pretrained(nama, dtype=torch.float16, device_map="cuda").eval()
        self.token = [self.tok.encode(l, add_special_tokens=False)[0] for l in LABEL_3]
        assert len(set(self.token)) == len(LABEL_3)  # token pertama setiap label harus berbeda

    @torch.inference_mode()
    def nilai(self, prompt, batas_token=4000):
        """Peluang setiap label, dibaca dari token pertama jawaban (setara greedy decoding yang dibatasi pada tiga label)."""
        teks = [self.tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompt]
        panjang = np.array([len(x) for x in self.tok(teks, add_special_tokens=False)["input_ids"]])
        urutan = np.argsort(-panjang)
        hasil = np.zeros((len(teks), len(LABEL_3)))
        a = 0
        while a < len(urutan):
            bagian = urutan[a:a + max(1, batas_token // panjang[urutan[a]])]  # dibatasi supaya VRAM tidak penuh
            a += len(bagian)
            masuk = self.tok([teks[i] for i in bagian], return_tensors="pt", padding=True, add_special_tokens=False).to(self.llm.device)
            logit = self.llm(**masuk, logits_to_keep=1, use_cache=False).logits[:, -1, self.token]
            hasil[bagian] = logit.float().softmax(-1).cpu().numpy()
        return hasil
