# import streamlit as st
# import requests
# import pandas as pd

# API_BASE = "http://127.0.0.1:8000"

# st.set_page_config(
#     page_title="UK Parliamentary Debate Intelligence",
#     layout="wide"
# )

# st.title("🏛️ UK Parliamentary Debate Intelligence System")

# tabs = st.tabs([
#     "🗣️ Analyze Speech",
#     "👤 Speaker Profile",
#     "⚖️ Compare Speakers"
# ])

# # -----------------------------
# # TAB 1: LONG SPEECH ANALYSIS
# # -----------------------------
# with tabs[0]:
#     st.header("Analyze Parliamentary Speech")

#     speech_text = st.text_area(
#         "Paste or write a parliamentary speech",
#         height=250
#     )

#     if st.button("Analyze Speech"):
#         if speech_text.strip() == "":
#             st.warning("Please enter a speech.")
#         else:
#             with st.spinner("Analyzing..."):
#                 response = requests.post(
#                     f"{API_BASE}/inference/long-speech",
#                     json={"text": speech_text}
#                 )

#             if response.status_code == 200:
#                 data = response.json()

#                 # -------------------------------
#                 # Topic Distribution Chart
#                 # -------------------------------
#                 st.subheader("📊 Topic Distribution")
#                 topic_dist = data["topic_distribution"]["overall_topic_distribution"]
#                 topic_series = pd.Series(topic_dist).sort_values(ascending=False)
#                 st.bar_chart(topic_series)

#                 # -------------------------------
#                 # Top Contributing Terms Chart
#                 # -------------------------------
#                 st.subheader("🔍 Top Contributing Terms")
#                 explanation = data["explanation"]["top_terms"]

#                 if explanation:
#                     terms_df = pd.DataFrame(explanation)
#                     terms_df = terms_df.set_index("term")  # index by term
#                     st.bar_chart(terms_df["score"])
#                 else:
#                     st.write("No top terms available.")

#                 # -------------------------------
#                 # Entity Table
#                 # -------------------------------
#                 st.subheader("🧠 Entities Extracted (per chunk)")
#                 for chunk in data["topic_distribution"]["chunk_explanations"]:
#                     st.write(f"**Chunk {chunk['chunk_id']}** — Predicted: {chunk['predicted_topic']}")
                    
#                     if chunk["entities"]:
#                         # Flatten for display
#                         ent_rows = []
#                         for label, vals in chunk["entities"].items():
#                             for v in vals:
#                                 ent_rows.append((label, v))
#                         ent_df = pd.DataFrame(ent_rows, columns=["Entity Type", "Entity"])
#                         st.table(ent_df)
#                     else:
#                         st.write("No entities found in this chunk.")

#             else:
#                 st.error("Backend error while analyzing speech.")

# # -----------------------------
# # TAB 2: SPEAKER PROFILE
# # -----------------------------
# with tabs[1]:
#     st.header("Speaker Profile Analysis")

#     speaker_name = st.text_input("Enter Speaker Name (e.g. Ian Lavery)")

#     if st.button("Get Speaker Profile"):
#         if speaker_name.strip() == "":
#             st.warning("Please enter a speaker name.")
#         else:
#             with st.spinner("Fetching speaker profile..."):
#                 response = requests.get(
#                     f"{API_BASE}/speaker/profile",
#                     params={"name": speaker_name}
#                 )

#             if response.status_code == 200:
#                 data = response.json()

#                 st.subheader(f"📌 {data['speaker']}")
#                 st.write(f"Total Speeches: **{data['total_speeches']}**")

#                 col1, col2, col3 = st.columns(3)

#                 with col1:
#                     st.subheader("📊 Topic Dominance")
#                     st.bar_chart(pd.Series(data["topic_distribution"]))

#                 with col2:
#                     st.subheader("🙂 Tone Distribution")
#                     st.bar_chart(pd.Series(data["tone_distribution"]))

#                 with col3:
#                     st.subheader("🧭 Stance Distribution")
#                     st.bar_chart(pd.Series(data["stance_distribution"]))

#             else:
#                 st.error("Speaker not found or backend error.")

# # -----------------------------
# # TAB 3: COMPARE TWO SPEAKERS
# # -----------------------------
# with tabs[2]:
#     st.header("Compare Two MPs")

#     col1, col2 = st.columns(2)

#     with col1:
#         speaker_a = st.text_input("Speaker A")

#     with col2:
#         speaker_b = st.text_input("Speaker B")

#     if st.button("Compare Speakers"):
#         if speaker_a.strip() == "" or speaker_b.strip() == "":
#             st.warning("Please enter both speaker names.")
#         else:
#             with st.spinner("Comparing speakers..."):
#                 response = requests.get(
#                     f"{API_BASE}/speaker/compare",
#                     params={"a": speaker_a, "b": speaker_b}
#                 )

#             if response.status_code == 200:
#                 data = response.json()

#                 col1, col2 = st.columns(2)

#                 with col1:
#                     st.subheader(data["speaker_a"]["speaker"])
#                     st.bar_chart(pd.Series(data["speaker_a"]["topic_distribution"]))

#                 with col2:
#                     st.subheader(data["speaker_b"]["speaker"])
#                     st.bar_chart(pd.Series(data["speaker_b"]["topic_distribution"]))

#             else:
#                 st.error("Error comparing speakers.")


import streamlit as st
import requests
import pandas as pd
import plotly.express as px

API_BASE = "http://127.0.0.1:8000"

# ----------------------------------
# PAGE CONFIG
# ----------------------------------
st.set_page_config(
    page_title="UK Parliamentary Debate Intelligence",
    layout="wide",
    page_icon="🏛️"
)

# ----------------------------------
# CUSTOM CSS
# ----------------------------------
st.markdown("""
<style>
.main-title {
    font-size: 36px;
    font-weight: 700;
}
.subtle-text {
    color: #6c757d;
}
.card {
    background-color: #ffffff;
    padding: 20px;
    border-radius: 14px;
    box-shadow: 0 4px 18px rgba(0,0,0,0.06);
    margin-bottom: 20px;
}
</style>
""", unsafe_allow_html=True)

# ----------------------------------
# TITLE
# ----------------------------------
st.markdown("<div class='main-title'>🏛️ UK Parliamentary Debate Intelligence</div>", unsafe_allow_html=True)
st.markdown("<p class='subtle-text'>AI-powered analysis of UK Parliamentary speeches</p>", unsafe_allow_html=True)
st.divider()

tabs = st.tabs([
    "🗣️ Speech Analysis",
    "👤 Speaker Profile",
    "⚖️ Compare MPs"
])

# ==========================================================
# TAB 1: SPEECH ANALYSIS
# ==========================================================
with tabs[0]:
    st.subheader("🗣️ Analyze Parliamentary Speech")

    speech_text = st.text_area(
        "Paste or write a parliamentary speech",
        height=260
    )

    if st.button("🔍 Analyze Speech", use_container_width=True):
        if not speech_text.strip():
            st.warning("Please enter a speech.")
        else:
            with st.spinner("Analyzing speech..."):
                response = requests.post(
                    f"{API_BASE}/inference/long-speech",
                    json={"text": speech_text}
                )

            if response.status_code == 200:
                data = response.json()

                # ---------------------------
                # Topic Distribution
                # ---------------------------
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.subheader("📊 Topic Distribution")

                topic_dist = data["topic_distribution"]["overall_topic_distribution"]
                df_topic = pd.DataFrame({
                    "Topic": topic_dist.keys(),
                    "Score": topic_dist.values()
                })

                fig = px.pie(
                    df_topic,
                    names="Topic",
                    values="Score",
                    hole=0.45
                )
                st.plotly_chart(fig, use_container_width=True)
                st.markdown("</div>", unsafe_allow_html=True)

                # ---------------------------
                # Top Contributing Terms
                # ---------------------------
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.subheader("🔍 Top Contributing Terms")

                explanation = data["explanation"]["top_terms"]
                if explanation:
                    df_terms = pd.DataFrame(explanation)
                    fig_terms = px.pie(
                        df_terms,
                        names="term",
                        values="score",
                        hole=0.4
                    )
                    st.plotly_chart(fig_terms, use_container_width=True)
                else:
                    st.info("No explanation terms available.")
                st.markdown("</div>", unsafe_allow_html=True)

                # ---------------------------
                # Entities per Chunk
                # ---------------------------
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.subheader("🧠 Entities Extracted")

                for chunk in data["topic_distribution"]["chunk_explanations"]:
                    with st.expander(f"Chunk {chunk['chunk_id']} — 🏷️ {chunk['predicted_topic']}"):
                        if chunk["entities"]:
                            rows = []
                            for label, values in chunk["entities"].items():
                                for v in values:
                                    rows.append((label, v))
                            st.dataframe(
                                pd.DataFrame(rows, columns=["Entity Type", "Entity"]),
                                use_container_width=True
                            )
                        else:
                            st.write("No entities found.")
                st.markdown("</div>", unsafe_allow_html=True)

            else:
                st.error("Backend error while analyzing speech.")

# ==========================================================
# TAB 2: SPEAKER PROFILE
# ==========================================================
with tabs[1]:
    st.subheader("👤 Speaker Profile Analysis")

    speaker_name = st.text_input("Enter Speaker Name")

    if st.button("📌 Get Speaker Profile", use_container_width=True):
        if not speaker_name.strip():
            st.warning("Please enter a speaker name.")
        else:
            with st.spinner("Fetching profile..."):
                response = requests.get(
                    f"{API_BASE}/speaker/profile",
                    params={"name": speaker_name}
                )

            if response.status_code == 200:
                data = response.json()

                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.markdown(f"### 🏛️ {data['speaker']}")
                st.write(f"**Total Speeches:** {data['total_speeches']}")
                st.markdown("</div>", unsafe_allow_html=True)

                col1, col2, col3 = st.columns(3)

                with col1:
                    fig = px.pie(
                        names=data["topic_distribution"].keys(),
                        values=data["topic_distribution"].values(),
                        title="📊 Topics",
                        hole=0.4
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col2:
                    fig = px.pie(
                        names=data["tone_distribution"].keys(),
                        values=data["tone_distribution"].values(),
                        title="🙂 Tone",
                        hole=0.4
                    )
                    st.plotly_chart(fig, use_container_width=True)

                with col3:
                    fig = px.pie(
                        names=data["stance_distribution"].keys(),
                        values=data["stance_distribution"].values(),
                        title="🧭 Stance",
                        hole=0.4
                    )
                    st.plotly_chart(fig, use_container_width=True)

            else:
                st.error("Speaker not found.")

# ==========================================================
# TAB 3: COMPARE MPs DASHBOARD
# ==========================================================
with tabs[2]:
    st.subheader("⚖️ MP Comparison Dashboard")

    # Input speakers
    col_input1, col_input2 = st.columns(2)
    with col_input1:
        speaker_a = st.text_input("Speaker A", key="compare_a")
    with col_input2:
        speaker_b = st.text_input("Speaker B", key="compare_b")

    if st.button("📊 Compare MPs", use_container_width=True):
        if not speaker_a.strip() or not speaker_b.strip():
            st.warning("Please enter both speaker names.")
        else:
            with st.spinner("Fetching speaker data..."):
                response = requests.get(
                    f"{API_BASE}/speaker/compare",
                    params={"a": speaker_a, "b": speaker_b}
                )

            if response.status_code == 200:
                data = response.json()

                if "error" in data:
                    st.error(data["error"])
                else:
                    speaker_data = [data["speaker_a"], data["speaker_b"]]
                    labels = ["Topics", "Tone", "Stance"]

                    # Side-by-side columns for each speaker
                    col_speaker_a, col_speaker_b = st.columns(2)

                    for col, speaker in zip([col_speaker_a, col_speaker_b], speaker_data):
                        col.markdown(f"### 🏛️ {speaker['speaker']}")
                        col.write(f"**Total Speeches:** {speaker['total_speeches']}")

                        # Three rows inside each speaker column for Topic, Tone, Stance
                        for dist_name, title, hole in zip(
                            ["topic_distribution", "tone_distribution", "stance_distribution"],
                            labels,
                            [0.4, 0.4, 0.4]
                        ):
                            fig = px.pie(
                                names=speaker[dist_name].keys(),
                                values=speaker[dist_name].values(),
                                hole=hole,
                                title=title
                            )
                            col.plotly_chart(fig, use_container_width=True)

                    st.divider()
            else:
                st.error("Error comparing speakers. Make sure backend is running.")