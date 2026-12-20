const $ = (id) => document.getElementById(id)
const angka = (v, d = 2) => v.toLocaleString('id-ID', { minimumFractionDigits: d, maximumFractionDigits: d })
const tanda = (v) => (v > 0 ? '+' : v < 0 ? '−' : '') + angka(Math.abs(v))
const aman = (t) => String(t).replace(/[&<>"']/g, (c) => `&#${c.charCodeAt(0)};`)
const label = (l) => `<span class="label ${l}">${l}</span>`
const SET = ['UA', 'UQ', 'UD'], PANJANG = { UA: 'Unseen Answers', UQ: 'Unseen Questions', UD: 'Unseen Domains' }
const WARNA = { E1: '#e0b83a', E2: '#f4a6c0', E3: '#b98a9b', E4: '#c63d72', E5: '#7d2248', E6: '#c63d72' }
const tabel = (kepala, baris) => `<table><thead><tr>${kepala.map((k) => `<th>${k}</th>`).join('')}</tr></thead><tbody>${
  baris.map(([a, ...b]) => `<tr><th>${a}</th>${b.map((s) => `<td>${s}</td>`).join('')}</tr>`).join('')}</tbody></table>`

// kelompok: [[nama, [[nilai, warna, keterangan], ...]], ...]
const kolom = (kelompok, legenda) => `<div class="kolom">${kelompok.map(([, isi]) =>
  `<div>${isi.map(([v, w, k]) => `<i role="img" aria-label="${k} ${angka(v)}" data-v="${angka(v, 1)}" style="height:${v}%;background:${w}"></i>`).join('')}</div>`).join('')}</div>
  <div class="bawah">${kelompok.map(([n]) => `<span>${n}</span>`).join('')}</div>
  <ul class="legenda">${legenda.map(([n, w]) => `<li><i style="background:${w}"></i>${n}</li>`).join('')}</ul>`

// ---------- Angka dari publikasi ----------
const LABEL5 = [['Correct', 2008], ['Partially correct', 1324], ['Contradictory', 499], ['Irrelevant', 1115], ['Non-domain', 23]]
$('label5').innerHTML = LABEL5.map(([n, v]) => `<div class="baris"><span>${n}</span><i style="width:${100 * v / 2008}%"></i><b>${angka(100 * v / 4969, 1)}%</b></div>`).join('')
const seri = (nama, warna, nilai) => ({ nama, warna, nilai })
const grafik = (set, daftar) => kolom(set.map((s, i) => [PANJANG[s], daftar.map((d) => [d.nilai[i], d.warna, d.nama])]), daftar.map((d) => [d.nama, d.warna]))
$('grafikReview').innerHTML = grafik(SET, [seri('Terbaik sebelumnya', '#e0b83a', [72, 57.5, 60]), seri('RAG + Claude 3 Haiku', '#f4a6c0', [74.9, 66.31, 65.61]), seri('RAG + Claude 3.5 Sonnet', '#c63d72', [78.51, 74.43, 73.25])])
$('grafikContoh').innerHTML = grafik(['UQ', 'UD'], [seri('Tanpa contoh', '#f4a6c0', [66.95, 65.93]), seri('Dengan contoh berlabel (maks.)', '#c63d72', [75.79, 78.81])])

// ---------- Hasil proyek ----------
const M = (kode, set, skema = '3-way') => H.metrik.find((m) => m.kode === kode && m.set === set && m.skema === skema)
const KODE = [...new Set(H.metrik.map((m) => m.kode))]
const E = KODE.filter((k) => k[0] === 'E')
const namaKode = (k) => k.startsWith('KNN') ? `${k} (tanpa LLM)` : k === 'Mayoritas' ? 'Label terbanyak' : k
$('grafikProyek').innerHTML = kolom(SET.map((s) => [PANJANG[s], E.filter((k) => M(k, s)).map((k) => [M(k, s).macro_f1, WARNA[k], k])]),
  [['E1', WARNA.E1], ['E2', WARNA.E2], ['E3', WARNA.E3], ['E4 (UA) / E6 (UQ, UD)', WARNA.E4], ['E5', WARNA.E5]])
$('tabelBeda').innerHTML = tabel(['Perbandingan', 'Set uji', 'Selisih', 'CI 95%', 'Nyata?'],
  H.beda.map((b) => [b.banding.replace(' - ', ' dibanding '), b.set, tanda(b.selisih), `${tanda(b.ci_bawah)} sampai ${tanda(b.ci_atas)}`, b.ci_bawah > 0 || b.ci_atas < 0 ? 'Ya' : 'Belum terbukti']))
$('tabelKelas').innerHTML = tabel(['Kode', 'Set uji', 'Correct', 'Contradictory', 'Incorrect'], H.kelas.map((k) => [k.kode, k.set, angka(k.correct), angka(k.contradictory), angka(k.incorrect)]))
function tampilMetrik() {
  const skema = $('skema').value
  $('tabelMetrik').innerHTML = tabel(['Kode', ...SET.flatMap((s) => [`${s} Acc`, `${s} macro-F1`, `${s} weighted-F1`])],
    KODE.map((k) => [namaKode(k), ...SET.flatMap((s) => { const m = M(k, s, skema); return m ? [angka(m.accuracy), angka(m.macro_f1), angka(m.weighted_f1)] : ['-', '-', '-'] })]))
}
$('skema').onchange = tampilMetrik

// ---------- Demo ----------
const KUNCI = { UA: 'E4', UQ: 'E6', UD: 'E6' }
let cocok = [], aktif = 0
function tampil() {
  const d = cocok[aktif]
  $('mundur').disabled = aktif <= 0
  $('maju').disabled = aktif >= cocok.length - 1
  $('jumlah').textContent = d ? `${aktif + 1} dari ${cocok.length}` : 'Tidak ada contoh'
  $('isiDemo').innerHTML = !d ? '' : `<div class="lebar">
      <div class="kartu"><p><span class="pil">${d.set}</span></p><h3>Pertanyaan</h3><p>${aman(d.soal)}</p><h3>Jawaban rujukan</h3><p>${aman(d.rujukan)}</p>
        <h3>Jawaban siswa</h3><p><b>${aman(d.jawaban)}</b></p></div>
      <div class="kartu"><h3>Label asli</h3><p>${label(d.label)}</p><h3>Label setiap konfigurasi</h3>
        ${tabel(['Kode', 'Prediksi', 'Hasil'], Object.entries(d.prediksi).map(([k, p]) => [k, label(p), p === d.label ? 'Benar' : 'Salah']))}</div>
    </div>
    <div class="kartu" style="margin-top:16px"><h3>Contoh yang diambil ${KUNCI[d.set]}</h3>
      ${d.soal_contoh ? `<p class="kecil">Dari pertanyaan latih yang paling mirip: ${aman(d.soal_contoh)}</p>` : ''}
      <ul>${d.contoh.map(([j, l]) => `<li>${aman(j)} ${label(l)}</li>`).join('')}</ul></div>`
}
function saring() {
  const set = $('fSet').value, hasil = $('fHasil').value
  cocok = H.contoh.filter((d) => (!set || d.set === set) && (!hasil || (d.prediksi[KUNCI[d.set]] === d.label) === (hasil === '1')))
  aktif = 0
  tampil()
}
$('fSet').onchange = $('fHasil').onchange = saring
$('maju').onclick = () => { aktif++; tampil() }
$('mundur').onclick = () => { aktif--; tampil() }

// ---------- Menu ----------
const HALAMAN = [...document.querySelectorAll('main > section')]
function buka() {
  const id = HALAMAN.some((s) => '#' + s.id === location.hash) ? location.hash : '#home'
  for (const s of HALAMAN) s.hidden = '#' + s.id !== id
  for (const a of document.querySelectorAll('nav a')) a.toggleAttribute('aria-current', a.getAttribute('href') === id)
  scrollTo(0, 0)
}
addEventListener('hashchange', buka)
tampilMetrik()
saring()
buka()
