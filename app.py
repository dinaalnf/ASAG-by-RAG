"""Demo penilaian: python app.py (butuh GPU)."""
import gradio as gr

from src.data import LABEL_3, muat
from src.grader import Penilai, susun_prompt
from src.retriever import Retriever

latih = muat()["train"].reset_index(drop=True)
retriever = Retriever(latih)
penilai = Penilai()


def nilai(soal, rujukan, jawaban, pakai_rag):
    if not (soal.strip() and rujukan.strip() and jawaban.strip()):
        raise gr.Error("Pertanyaan, jawaban rujukan, dan jawaban siswa harus diisi.")
    contoh = []
    if pakai_rag:
        baru = latih.iloc[:1].assign(question=soal, student_answer=jawaban)
        nomor = retriever.ambil(baru, lintas_soal=soal not in retriever.indeks)[0]
        contoh = [(latih.at[i, "student_answer"], latih.at[i, "label"]) for i in nomor]
    peluang = penilai.nilai([susun_prompt(jawaban, soal, rujukan, contoh)])[0]
    return {l: float(p) for l, p in zip(LABEL_3, peluang)}, contoh


awal = latih.iloc[0]
demo = gr.Interface(
    nilai,
    [gr.Textbox(awal["question"], label="Pertanyaan", lines=3), gr.Textbox(awal["reference_answer"], label="Jawaban rujukan", lines=2),
     gr.Textbox(awal["student_answer"], label="Jawaban siswa", lines=2), gr.Checkbox(True, label="Pakai contoh hasil retrieval (RAG)")],
    [gr.Label(label="Label"), gr.Dataframe(headers=["Contoh jawaban", "Label"], label="Contoh yang diambil")],
    title="Penilaian Jawaban Singkat dengan RAG", description="Dina Al Fatihah Nur Fauziah, 251012000067. Skor adalah usulan, guru tetap memutuskan.",
)

if __name__ == "__main__":
    demo.launch()
