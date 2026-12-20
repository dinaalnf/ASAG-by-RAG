"""Embedding dan indeks vektor untuk mengambil contoh jawaban berlabel dari data latih."""
import faiss
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

ENCODER = "sentence-transformers/all-MiniLM-L6-v2"


class Retriever:
    def __init__(self, latih, encoder=ENCODER):
        self.latih = latih.reset_index(drop=True)
        self.model = SentenceTransformer(encoder) if isinstance(encoder, str) else encoder
        vektor = self._vektor(self.latih["student_answer"])
        self.indeks = {q: (g.index.to_numpy(), self._indeks(vektor[g.index])) for q, g in self.latih.groupby("question")}
        self.soal = list(self.indeks)
        self.indeks_soal = self._indeks(self._vektor(self.soal))

    def _vektor(self, teks):
        return self.model.encode(list(teks), normalize_embeddings=True, batch_size=128, show_progress_bar=False).astype("float32")

    @staticmethod
    def _indeks(vektor):
        indeks = faiss.IndexFlatIP(vektor.shape[1])  # vektor ternormalisasi, jadi sama dengan cosine similarity
        indeks.add(vektor)
        return indeks

    def soal_termirip(self, soal):
        """Untuk E6: pertanyaan data latih yang paling mirip dengan setiap pertanyaan baru."""
        unik = list(dict.fromkeys(soal))
        urut = self.indeks_soal.search(self._vektor(unik), 1)[1][:, 0]
        peta = {q: self.soal[i] for q, i in zip(unik, urut)}
        return [peta[q] for q in soal]

    def ambil(self, uji, k=5, lintas_soal=False):
        """Nomor baris data latih untuk k contoh paling mirip. Contoh selalu berasal dari satu pertanyaan."""
        soal = self.soal_termirip(uji["question"]) if lintas_soal else list(uji["question"])
        hasil = []
        for q, v in zip(soal, self._vektor(uji["student_answer"])):
            nomor, indeks = self.indeks[q]
            hasil.append(nomor[indeks.search(v[None], min(k, len(nomor)))[1][0]])
        return hasil

    def acak(self, uji, k=5, seed=0):
        """Untuk E3: k contoh acak dari pertanyaan yang sama."""
        rng = np.random.default_rng(seed)
        return [rng.choice(self.indeks[q][0], min(k, len(self.indeks[q][0])), replace=False) for q in uji["question"]]


def fine_tune(latih, epoch=2, batch=64, lr=2e-5, seed=42):
    """Untuk E5. Sesama jawaban correct pada satu pertanyaan dianggap mirip (1), correct dan bukan correct tidak mirip (0)."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    pasangan = []
    for _, g in latih.groupby("question"):
        benar = [g["reference_answer"].iloc[0], *g.loc[g["label"] == "correct", "student_answer"]]
        salah = list(g.loc[g["label"] != "correct", "student_answer"])
        for jawaban in benar[1:]:
            pasangan.append((jawaban, benar[rng.integers(len(benar))], 1.0))
        for jawaban in salah:
            pasangan.append((jawaban, benar[rng.integers(len(benar))], 0.0))
    model = SentenceTransformer(ENCODER)
    alat = model.device
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    model.train()
    for e in range(epoch):
        total = 0.0
        urutan = rng.permutation(len(pasangan))
        for a in range(0, len(urutan), batch):
            kiri, kanan, target = zip(*[pasangan[i] for i in urutan[a:a + batch]])
            vektor = []
            for teks in (kiri, kanan):
                masuk = {n: t.to(alat) for n, t in model.tokenize(list(teks)).items() if torch.is_tensor(t)}
                vektor.append(model(masuk)["sentence_embedding"])
            rugi = torch.nn.functional.mse_loss(torch.cosine_similarity(*vektor), torch.tensor(target, device=alat))
            opt.zero_grad()
            rugi.backward()
            opt.step()
            total += rugi.item() * len(kiri)
        print(f"fine-tune epoch {e + 1}: loss {total / len(pasangan):.4f}")
    return model.eval()
