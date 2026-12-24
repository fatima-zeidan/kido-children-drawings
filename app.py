"""
Drawing Companion: a small app for school counsellors, teachers and therapists.

    streamlit run app.py

Needs models/app_model.joblib, made by `python train_app_model.py`.
Everything runs on this computer; uploaded drawings and texts are not saved.
"""
from __future__ import annotations

import io
import re

import pandas as pd
import streamlit as st

import kido_app_core as core

st.set_page_config(page_title="Drawing Companion", layout="wide")


@st.cache_resource
def get_model():
    return core.load_model()


try:
    MODEL = get_model()
except FileNotFoundError:
    st.error("The model file is missing. Run `python train_app_model.py` once, then start the app again.")
    st.stop()

PERF = MODEL["performance"]
QUESTIONS = [
    "Can you tell me about your drawing?",
    "What is happening in this picture?",
    "How does the person in the drawing feel? What happened before this?",
    "Is there anything you would like to add or change?",
]

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.header("Settings")
    lang_label = st.radio("Language of the child's words", ["English", "Türkçe"], horizontal=True)
    LANG = "en" if lang_label == "English" else "tr"
    if LANG == "tr":
        st.caption("The Turkish word lists are a first version and have been checked less than the English ones.")
    st.divider()
    st.caption("Runs on this computer. Drawings and texts are only kept while this page is open and are never saved.")
    if MODEL.get("mock"):
        st.warning("This copy of the app was trained on test data, not on KIDO. Its answers mean nothing.")

st.title("Drawing Companion")
st.write(
    "A helper for school counsellors, teachers and therapists who use drawings to start conversations with children. "
    "It describes the feeling a drawing seems to express, explains why in plain words, and makes sure that "
    "worrying things a child writes are read by an adult. It describes drawings, not children, and it does not "
    "diagnose anything."
)
st.caption("Made for scans of drawings by children aged 6 to 14. It reads colour and layout, so it cannot recognise "
           "faces or objects, and it cannot tell whether a picture is a child's drawing.")


# ---------------------------------------------------------------- shared pieces
def show_concerns(result: dict, text: str):
    today = [c for c in result["concerns"] if c["level"] == "today"]
    soon = [c for c in result["concerns"] if c["level"] == "soon"]
    if today:
        st.error(
            "**Please read what this child wrote today.** "
            + "It may be about: " + "; ".join(c["about"] for c in today) + ".\n\n"
            "This is not a finding: a word list matched, and a person has to read the words in context. "
            "If they mean what they seem to mean, follow your school's child-protection procedure and tell "
            "your safeguarding lead today. When you talk with the child, listen and let them use their own words, "
            "do not ask leading questions or promise to keep a secret, and write down what they said."
        )
    if soon:
        st.warning("**Worth a conversation soon.** It may be about: " + "; ".join(c["about"] for c in soon) + ".")
    if result["concerns"]:
        shown = text
        for c in result["concerns"]:
            shown = re.sub(re.escape(c["words"]), lambda m: f"**{m.group(0)}**", shown, flags=re.I)
        st.markdown(f"> {shown}")


def show_text(text: str):
    if not text.strip():
        return
    r = core.analyse_text(text, LANG)
    st.subheader("The child's words")
    show_concerns(r, text)
    if r["themes"]:
        st.write("Themes: " + ", ".join(f"`{t}`" for t in r["themes"]))
    else:
        st.write("No theme from our lists was found.")
    if r["names"]:
        st.caption(f"The child names the feeling directly ({'sad' if r['names'] == 'Sadness' else 'happy'}). "
                   "What children say about their own drawing is a better guide than the drawing itself.")


def show_drawing_result(res: dict, label: str = "The drawing"):
    for i in res["issues"]:
        (st.error if i["level"] == "stop" else st.warning)(i["text"])
    if any(i["level"] == "stop" for i in res["issues"]):
        st.info(f"**{label}: no estimate.** The app does not describe a picture it cannot read properly.")
        return
    v, p = res["verdict"], res["p_sad"]
    if v == "not sure":
        st.info(f"**{label}: not sure.** The model does not lean clearly either way "
                f"(estimate {p:.0%} sad). This happens for about half of all drawings, and it is better to say so "
                "than to guess.")
    else:
        if v == "looks sad":
            st.warning(f"**{label} looks sad** (estimate {p:.0%} sad).")
        else:
            st.success(f"**{label} looks happy** (estimate {p:.0%} sad).")
    if res["look_closer"]:
        st.caption("Above the screening threshold: worth a closer look and a conversation.")
    e = res["explanation"]
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Pointing towards sad**")
        st.markdown("\n".join(f"- {w}" for w in e["towards_sad"]) or "nothing stands out")
    with c2:
        st.markdown("**Pointing towards happy**")
        st.markdown("\n".join(f"- {w}" for w in e["towards_happy"]) or "nothing stands out")
    st.caption("The explanation comes from a simpler model whose reasons can be read exactly. It describes the "
               "picture: how much colour, which colours, where things are on the page.")


# ---------------------------------------------------------------- tabs
tab1, tab2, tab3, tab4 = st.tabs(["One drawing", "Two drawings by one child", "A whole class",
                                  "How to use this responsibly"])

with tab1:
    left, right = st.columns([1, 1.2])
    with left:
        up = st.file_uploader("Scan or photo of the drawing", type=["jpg", "jpeg", "png"], key="one")
        text = st.text_area("What the child said or wrote about it (optional)", key="one_text", height=100)
        grade = st.selectbox("Grade (optional)", ["not given"] + list(range(1, 9)), key="one_grade")
    with right:
        if up is not None:
            img = core.read_image(up.getvalue())
            if img is None:
                st.error("This file could not be read as an image.")
            else:
                st.image(up.getvalue(), width="stretch")
                with st.spinner("Looking at the drawing ..."):
                    res = core.analyse_drawing(img, MODEL)
                show_drawing_result(res)
                note = core.grade_note(None if grade == "not given" else int(grade))
                if note:
                    st.info(note)
        show_text(text)
        if up is not None or text.strip():
            with st.expander("Questions that help a child talk about a drawing"):
                st.markdown("\n".join(f"- {q}" for q in QUESTIONS))
                st.caption("Open questions let the child explain in their own words. Avoid telling them what "
                           "you think the drawing means.")

with tab2:
    st.write("Children draw very differently, so it can help to compare a new drawing with an earlier one by the "
             "same child. In our tests this picked the sadder of a child's two drawings about 3 times in 4: "
             "better for older children (about 4 in 5) than for grades 1 to 3 (about 2 in 3).")
    c1, c2 = st.columns(2)
    with c1:
        ua = st.file_uploader("Drawing A (for example an earlier drawing)", type=["jpg", "jpeg", "png"], key="a")
    with c2:
        ub = st.file_uploader("Drawing B (for example a new drawing)", type=["jpg", "jpeg", "png"], key="b")
    if ua is not None and ub is not None:
        ia, ib = core.read_image(ua.getvalue()), core.read_image(ub.getvalue())
        if ia is None or ib is None:
            st.error("One of the files could not be read as an image.")
        else:
            with st.spinner("Comparing ..."):
                cmp_ = core.compare(ia, ib, MODEL)
            c1.image(ua.getvalue(), width="stretch")
            c2.image(ub.getvalue(), width="stretch")
            c1.metric("Estimate for A", f"{cmp_['a']['p_sad']:.0%} sad")
            c2.metric("Estimate for B", f"{cmp_['b']['p_sad']:.0%} sad")
            for side, r in (("A", cmp_["a"]), ("B", cmp_["b"])):
                for i in r["issues"]:
                    st.warning(f"Drawing {side}: {i['text']}")
            st.subheader(cmp_["which"][0].upper() + cmp_["which"][1:])
            if cmp_["changes"]:
                st.markdown("What differs most:\n" + "\n".join(f"- {c}" for c in cmp_["changes"]))
            if cmp_["a"]["issues"] or cmp_["b"]["issues"]:
                st.caption("At least one picture has a scan warning, so part of the difference may come from how "
                           "it was captured rather than from the drawing. Compare scans made the same way.")
            st.caption("A change between two drawings is a reason to ask the child about them, not a conclusion.")

with tab3:
    st.write("Upload the drawings of a class. You can also upload a CSV file with two columns, `file` and `text`, "
             "containing what each child wrote. The list puts the children's words that need reading first.")
    ups = st.file_uploader("Drawings", type=["jpg", "jpeg", "png"], accept_multiple_files=True, key="many")
    csv = st.file_uploader("Children's words (optional CSV with columns file, text)", type=["csv"], key="csv")
    if ups:
        texts = {}
        if csv is not None:
            try:
                t = pd.read_csv(csv)
                texts = dict(zip(t["file"].astype(str), t["text"].fillna("").astype(str)))
            except Exception:
                st.error("The CSV file needs two columns called file and text.")
        with st.spinner(f"Looking at {len(ups)} drawings ..."):
            table = core.batch([(u.name, u.getvalue()) for u in ups], texts, LANG, MODEL)
        n_today = int((table["read today"] != "").sum())
        n_soon = int((table["worth a talk"] != "").sum())
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Drawings", len(table))
        m2.metric("Words to read today", n_today)
        m3.metric("Worth a talk", n_soon)
        m4.metric("Drawings that look sad", int((table["drawing"] == "looks sad").sum()))
        if n_today:
            st.error(f"{n_today} child(ren) wrote something an adult should read today. They are at the top of the list.")
        st.dataframe(table, hide_index=True, column_config={
            "P(sad)": st.column_config.NumberColumn("estimate (sad)", format="%.2f"),
            "child's words": st.column_config.TextColumn(width="large"),
            "scan": st.column_config.TextColumn("scan check")})
        st.download_button("Download the list (CSV)", table.to_csv(index=False).encode("utf-8"),
                           "class_overview.csv", "text/csv")
        th = table["themes"].str.split(", ").explode()
        th = th[th.fillna("") != ""]
        if len(th):
            st.subheader("What the class wrote about")
            st.bar_chart(th.value_counts())
        st.caption("This list is a reading order for adults, not a ranking of children. Please do not share it "
                   "beyond the people who support these children.")

with tab4:
    st.subheader("What the app can do")
    st.markdown(
        f"""
- **Describe the feeling a drawing seems to express.** On {PERF['n_test']:,} drawings by children it had never seen,
  the model was right {PERF['balanced_accuracy']:.0%} of the time (balanced accuracy). When it is confident, which
  happens for {PERF['decided_share']:.0%} of drawings, it is right {PERF['decided_accuracy']:.0%} of the time;
  otherwise it says "not sure".
- **Point out drawings worth a closer look.** At the screening threshold it catches {PERF['screen_recall']:.0%} of
  sad drawings but marks {PERF['screen_flagged']:.0%} of all drawings, so it saves little work on its own.
- **Explain its answer** in terms of colours and layout, and **compare** two drawings by the same child.
- **Make sure worrying words reach an adult.** If a child writes about being hurt by an adult, about wanting to die,
  being touched or abused, being left without care or being afraid of someone at home, the app asks you to read it today. Parents arguing, being home alone and being bullied by other children are marked as worth a talk.
"""
    )
    st.subheader("What it cannot do")
    st.markdown(
        """
- **It cannot tell what happens in a child's life or at home, and it cannot detect abuse from a drawing.**
  Reviews of the research have found no drawing sign or scoring system that reliably separates abused from
  non-abused children, and the data the model learned from contains nothing about children's home lives.
  A model that claimed to do this would mostly raise false alarms about families.
- **It cannot diagnose** depression, anxiety or any other condition. The children in the data were asked to draw
  a happy and a sad picture; the model learned how children *show* these feelings on paper, not how they feel.
- **It is least reliable for the youngest children.** Most children in grades 1 to 3 have not yet learned the usual
  visual signs of sadness.
- **It is sensitive to how the drawing is captured.** Darker scans or phone photos change many answers.
- **It cannot see what is drawn.** It measures colour, layout and texture, not faces or objects, so a smiling face
  drawn in pencil can still look sad to it. It also cannot tell whether a picture is a child's drawing at all:
  photos, printed colouring pages and adult artwork get an estimate that means nothing.
- **The word lists can miss things and can match harmless sentences.** They only decide what an adult should read.
"""
    )
    st.subheader("Good practice")
    st.markdown(
        """
- Use it to prepare a conversation, never instead of one. Ask the child about the drawing in open questions.
- A child's own words always count more than the model's estimate.
- If a child tells you, or writes, that someone is hurting them, follow your school's child-protection procedure
  and involve your safeguarding lead. The app does not report anything to anyone.
- Get consent from parents or guardians before collecting children's drawings, and keep them private.
"""
    )
    st.caption("Built on the KIDO dataset (Çiftçi et al., IEEE Access 2025). Trained on "
               f"{PERF['n_train']:,} drawings from Turkish primary and secondary schools; results may differ elsewhere.")
