import os
import re
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
from Sastrawi.StopWordRemover.StopWordRemoverFactory import StopWordRemoverFactory

st.set_page_config(
    page_title="Analisis Sentimen AI Art (PSD Kel. 6)",
    layout="wide",
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models.joblib")
OUT_DIR = os.path.abspath(os.path.join(BASE_DIR, "..", "output"))

NEGATORS = {
    "not", "no", "never", "none", "nobody", "nothing", "neither", "nor", "without", "cannot",
    "tidak", "bukan", "belum", "tak", "gak", "ga", "nggak", "ngga", "enggak", "kagak", "jangan", "tanpa",
}

CONTRACTIONS = [
    (r"can't", "can not"),
    (r"cannot", "can not"),
    (r"won't", "will not"),
    (r"shan't", "shall not"),
    (r"n't\b", " not"),
]


@st.cache_resource
def load_nlp_resources():
    for pkg in ("stopwords", "wordnet", "omw-1.4"):
        nltk.download(pkg, quiet=True)
    en_stop = set(stopwords.words("english"))
    id_stop = (
        set(stopwords.words("indonesian"))
        | set(StopWordRemoverFactory().get_stop_words())
        | {"yg", "dgn", "nya", "sih", "dong", "deh", "kok", "aja", "udah", "udh", "banget", "bgt"}
    )
    stop_words = (en_stop | id_stop) - NEGATORS
    lemmatizer = WordNetLemmatizer()
    id_stemmer = StemmerFactory().create_stemmer()
    return en_stop, id_stop, stop_words, lemmatizer, id_stemmer


@st.cache_resource
def load_models():
    return joblib.load(MODEL_PATH)


def clean_for_label(text: str) -> str:
    t = str(text).lower().replace("\u2019", "'").replace("\u2018", "'")
    t = re.sub(r"http\S+|www\.\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    for pat, rep in CONTRACTIONS:
        t = re.sub(pat, rep, t)
    t = re.sub(r"'\w*", "", t)
    t = re.sub(r"[^a-z\s]", " ", t)
    t = re.sub(r"(.)\1{2,}", r"\1\1", t)
    return re.sub(r"\s+", " ", t).strip()


def preprocess_text(text: str, en_stop, id_stop, stop_words, lemmatizer, id_stemmer):
    cleaned = clean_for_label(text)
    tokens = cleaned.split()
    en_hits = sum(t in en_stop for t in tokens)
    id_hits = sum(t in id_stop for t in tokens)
    lang = "id" if id_hits > en_hits else "en"

    out = []
    for t in tokens:
        if t in stop_words or len(t) < 2:
            continue
        if lang == "id":
            out.append(id_stemmer.stem(t))
        else:
            out.append(lemmatizer.lemmatize(lemmatizer.lemmatize(t, "v"), "n"))
    return " ".join(out), lang


def explain_prediction(pipe, text_clean: str, top_k: int = 8):
    vec = pipe.named_steps["tfidf"]
    clf = pipe.named_steps["clf"]
    x_vec = vec.transform([text_clean])
    nz_idx = x_vec.nonzero()[1]
    if len(nz_idx) == 0:
        return []
    feat_names = vec.get_feature_names_out()
    classes = list(clf.classes_)

    if hasattr(clf, "coef_"):
        weights = clf.coef_[0]
    elif hasattr(clf, "feature_log_prob_"):
        weights = clf.feature_log_prob_[1] - clf.feature_log_prob_[0]
    else:
        return []

    contribs = []
    for idx in nz_idx:
        score = float(x_vec[0, idx] * weights[idx])
        arah = classes[1] if score >= 0 else classes[0]
        contribs.append({"Fitur": feat_names[idx], "Kontribusi": round(score, 4), "Arah Sentimen": arah})
    contribs.sort(key=lambda d: abs(d["Kontribusi"]), reverse=True)
    return contribs[:top_k]


try:
    en_stop, id_stop, stop_words, lemmatizer, id_stemmer = load_nlp_resources()
    bundle = load_models()
except Exception as exc:
    st.error(f"Gagal memuat resource atau model: {exc}")
    st.stop()

st.title("Analisis Sentimen Komentar YouTube: Generative AI dalam Seni 2D")
st.caption("Kelompok 6 (Projek Sains Data) | Model TF-IDF + Linear SVM, Multinomial NB, & Complement NB")

with st.sidebar:
    st.header("Pengaturan Model")
    model_name = st.selectbox(
        "Pilih Model Klasifikasi",
        ["Linear SVM", "Multinomial Naive Bayes", "Complement Naive Bayes"],
        index=0,
    )
    m_info = bundle["metrics"][model_name]
    st.metric("Akurasi Data Uji (20%)", f"{m_info['test_acc']:.2f}%")
    st.metric("F1-Macro Data Uji", f"{m_info['test_f1']:.2f}%")
    st.metric("Nested CV 5x3 (F1-Macro)", f"{m_info['cv_f1']}%")
    st.markdown(
        "**Catatan:** Model dilatih pada klasifikasi biner (**Positif** vs **Negatif**) "
        "menggunakan dataset komentar YouTube (n = 8.374 setelah pembersihan)."
    )

tab_pred, tab_batch, tab_summary = st.tabs([
    "Prediksi Komentar",
    "Prediksi Batch (CSV)",
    "Ringkasan Hasil Penelitian",
])

with tab_pred:
    st.subheader("Uji Prediksi Sentimen Komentar")
    contoh = {
        "Pilih contoh komentar...": "",
        "Contoh Positif": "AI tools are really impressive and helpful for concept artists to explore ideas faster.",
        "Contoh Negatif": "This is soulless theft, AI art is not real art and hurts human artists.",
        "Contoh Negasi": "I do not hate technology, but stealing artists' work without consent is not acceptable.",
    }
    pilihan = st.selectbox("Gunakan contoh cepat (opsional):", list(contoh.keys()))
    default_txt = contoh[pilihan]

    user_text = st.text_area(
        "Masukkan komentar (Bahasa Inggris atau Indonesia):",
        value=default_txt,
        height=120,
        placeholder="Ketik atau tempel komentar YouTube di sini...",
    )

    if st.button("Prediksi Sentimen", type="primary"):
        if not user_text.strip():
            st.warning("Teks komentar masih kosong. Silakan masukkan komentar terlebih dahulu.")
        else:
            text_clean, lang = preprocess_text(
                user_text, en_stop, id_stop, stop_words, lemmatizer, id_stemmer
            )
            if len(text_clean.split()) == 0:
                st.warning("Setelah pembersihan stopword, tidak ada kata bermakna yang tersisa untuk diprediksi.")
            else:
                pipe = bundle[model_name]
                pred = pipe.predict([text_clean])[0]

                col1, col2, col3 = st.columns(3)
                col1.metric("Prediksi Sentimen", pred)
                if hasattr(pipe.named_steps["clf"], "decision_function"):
                    margin = float(pipe.decision_function([text_clean])[0])
                    col2.metric("Skor Margin SVM", f"{margin:+.3f}")
                elif hasattr(pipe.named_steps["clf"], "predict_proba"):
                    probs = pipe.predict_proba([text_clean])[0]
                    conf = float(np.max(probs)) * 100
                    col2.metric("Probabilitas Kelas", f"{conf:.1f}%")
                col3.metric("Bahasa Terdeteksi", lang.upper())

                with st.expander("Detail Preprocessing & Kontribusi Fitur TF-IDF", expanded=True):
                    st.write("**Teks setelah preprocessing (`text_clean`):**", f"`{text_clean}`")
                    contribs = explain_prediction(pipe, text_clean)
                    if contribs:
                        st.dataframe(pd.DataFrame(contribs), width="stretch", hide_index=True)
                    else:
                        st.info("Tidak ada fitur teks yang cocok dengan kosakata pelatihan.")

with tab_batch:
    st.subheader("Prediksi Massal dari File CSV")
    st.write("Unggah file `.csv` yang memiliki kolom bernama **`text`**.")
    uploaded = st.file_uploader("Pilih file CSV", type=["csv"])
    if uploaded is not None:
        try:
            df_up = pd.read_csv(uploaded)
            if "text" not in df_up.columns:
                st.error("Kolom `text` tidak ditemukan pada file CSV yang diunggah.")
            elif len(df_up) == 0:
                st.warning("File CSV kosong.")
            else:
                cleaned_list = []
                langs = []
                for txt in df_up["text"].fillna("").astype(str):
                    tc, lg = preprocess_text(txt, en_stop, id_stop, stop_words, lemmatizer, id_stemmer)
                    cleaned_list.append(tc)
                    langs.append(lg)
                pipe = bundle[model_name]
                preds = pipe.predict(cleaned_list)
                out_df = df_up.copy()
                out_df["lang_detected"] = langs
                out_df["text_clean"] = cleaned_list
                out_df["prediksi_sentimen"] = preds

                st.success(f"Berhasil memprediksi {len(out_df)} baris menggunakan {model_name}.")
                st.dataframe(out_df[["text", "prediksi_sentimen", "lang_detected"]].head(50), width="stretch")
                csv_bytes = out_df.to_csv(index=False).encode("utf-8-sig")
                st.download_button(
                    "Unduh Hasil Prediksi (CSV)",
                    data=csv_bytes,
                    file_name="hasil_prediksi_sentimen.csv",
                    mime="text/csv",
                )
        except Exception as exc:
            st.error(f"Gagal memproses CSV: {exc}")

with tab_summary:
    st.subheader("Ringkasan Hasil Penelitian (Data Terverifikasi)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Komentar Mentah", "10.779")
    c2.metric("Komentar Bersih", "10.281")
    c3.metric("Data Pemodelan Biner", "8.374")
    c4.metric("Validasi Manual (Kappa)", "0,181")

    st.markdown(
        """
        **Perbandingan Performa Model:**
        - **Linear SVM (`class_weight='balanced'`, `C=0,5`, `ngram=(1,2)`):** Akurasi Test **81,37%**, F1-Macro Test **80,56%**, Nested Stratified CV 5x3 **80,14 ± 1,06%**.
        - **Multinomial NB & Complement NB:** Akurasi Test **77,01%**, F1-Macro Test **75,98%**, Nested Stratified CV 5x3 **76,98 ± 0,80%**.
        - **Baseline Dummy (`most_frequent`):** Akurasi **60,43%**, F1-Macro **37,67%**.
        - **Uji Signifikansi:** Linear SVM unggul **+3,16 poin %** secara signifikan (`t = -5,482`, `p = 0,0001`; McNemar `p < 0,0001`).
        - **Uji Ablasi (hapus 2.557 kata kamus lexicon):** F1-Macro turun menjadi **57,62%** (SVM) dan **56,10%** (MNB/CNB), mengonfirmasi ketergantungan model pada kosakata kamus pelabelan.
        """
    )

    chart_files = [
        ("Distribusi Sentimen", "distribusi_sentimen.png"),
        ("Confusion Matrix", "confusion_matrix.png"),
        ("Kata Dominan Komentar Negatif", "kata_dominan_negatif.png"),
    ]
    for title, fname in chart_files:
        fpath = os.path.join(OUT_DIR, fname)
        if os.path.exists(fpath):
            st.markdown(f"**{title}**")
            st.image(fpath, width="stretch")
