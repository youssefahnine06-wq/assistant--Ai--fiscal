import streamlit as st
import uuid

from rag_pipeline import RAGPipeline
from conversation_store import (
    initialize_database,
    load_conversations,
    save_conversation,
    delete_conversation,
    rename_conversation
)

initialize_database()

st.set_page_config(
    page_title="Assistant IA Fiscal Marocain",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ==========================================
# DESIGN ET COULEURS
# ==========================================

st.markdown("""
<style>
.stApp {
    background-color: #FAFAF6;
    color: #12345A;
}

[data-testid="stHeader"] {
    background-color: #FAFAF6;
}

[data-testid="stSidebar"] {
    background-color: #EAF5FF;
    border-right: 1px solid #D3E5F5;
}

[data-testid="stSidebar"] > div:first-child {
    background-color: #EAF5FF;
    padding-top: 20px;
}

h1, h2, h3, p, label {
    color: #12345A !important;
}

h1, h2, h3 {
    font-weight: 800 !important;
}

[data-testid="stSidebar"] h1 {
    font-size: 19px !important;
    line-height: 1.3;
}

.stButton > button {
    background-color: #D7EAFB !important;
    color: #12345A !important;
    border: 1px solid #B9D5EE !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    min-height: 40px;
}

.stButton > button:hover {
    background-color: #C4DFF5 !important;
    border-color: #8FB9DE !important;
}

[data-testid="stChatMessage"] {
    background-color: #D7EAFB !important;
    border: 1px solid #B9D5EE !important;
    border-radius: 14px !important;
    padding: 18px !important;
    margin-bottom: 14px !important;
}

[data-testid="stChatMessage"] p,
[data-testid="stChatMessage"] li {
    color: #12345A !important;
}

[data-testid="stChatInput"] {
    background-color: #D7EAFB !important;
    border: 1px solid #B9D5EE !important;
    border-radius: 14px !important;
}

[data-testid="stChatInput"] textarea {
    background-color: #D7EAFB !important;
    color: #12345A !important;
    font-weight: 600 !important;
}

[data-testid="stChatInput"] textarea::placeholder {
    color: #45627F !important;
}

[data-testid="stBottom"] {
    background-color: #FAFAF6 !important;
}

[data-testid="stBottom"] > div {
    background-color: #FAFAF6 !important;
}

hr {
    border-color: #D3E5F5 !important;
}

[data-testid="stCaptionContainer"] {
    color: #45627F !important;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] {
    max-width: 100%;
    min-width: 0;
    overflow-x: auto;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] table {
    width: 100%;
    max-width: 100%;
    table-layout: fixed;
    border-collapse: collapse;
}

[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] th,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] td {
    color: #12345A !important;
    overflow-wrap: anywhere;
    white-space: normal;
}

/* Visibilité du bouton de la barre latérale */
[data-testid="stSidebarCollapsedControl"] button,
[data-testid="stSidebarCollapseButton"] button {
    color: #12345A !important;
    background-color: #D7EAFB !important;
    border: 1px solid #12345A !important;
    opacity: 1 !important;
}

[data-testid="stSidebarCollapsedControl"] svg,
[data-testid="stSidebarCollapseButton"] svg {
    fill: #12345A !important;
    color: #12345A !important;
    stroke: #12345A !important;
}

[data-testid="stSidebarCollapsedControl"] button:hover,
[data-testid="stSidebarCollapseButton"] button:hover {
    background-color: #B9D5EE !important;
}

</style>
""", unsafe_allow_html=True)


# ==========================================
# CHARGEMENT DU SYSTEME RAG
# ==========================================

@st.cache_resource
def get_rag():
    return RAGPipeline()


# ==========================================
# INITIALISATION DES CONVERSATIONS
# ==========================================

if "conversations" not in st.session_state:
    st.session_state.conversations = load_conversations()

    if not st.session_state.conversations:
        first_id = str(uuid.uuid4())

        st.session_state.conversations[first_id] = {
            "title": "Nouvelle conversation",
            "messages": []
        }

        save_conversation(
            first_id,
            "Nouvelle conversation",
            []
        )

    st.session_state.active_conversation = next(
        iter(st.session_state.conversations)
    )


# ==========================================
# BARRE LATERALE
# ==========================================

with st.sidebar:

    st.title("Assistant IA Fiscal Marocain")

    if st.button(
        "＋ Nouvelle conversation",
        type="primary",
        use_container_width=True
    ):
        new_id = str(uuid.uuid4())

        st.session_state.conversations[new_id] = {
            "title": "Nouvelle conversation",
            "messages": []
        }

        save_conversation(
            new_id,
            "Nouvelle conversation",
            []
        )

        st.session_state.active_conversation = new_id
        st.rerun()

    st.divider()
    st.subheader("Historique")

    search_query = st.text_input(
        "Rechercher une conversation",
        placeholder="Saisir un titre...",
        key="conversation_search"
    )

    filtered_conversations = [
        (conv_id, conv)
        for conv_id, conv in st.session_state.conversations.items()
        if search_query.lower() in conv["title"].lower()
    ]

    for conv_id, conv in reversed(filtered_conversations):

        col1, col2, col3 = st.columns([5, 1, 1])

        with col1:
            if st.button(
                conv["title"],
                key=f"open_{conv_id}",
                use_container_width=True
            ):
                st.session_state.active_conversation = conv_id
                st.rerun()

        with col2:
            if st.button("✎", key=f"rename_{conv_id}"):
                st.session_state[f"editing_{conv_id}"] = True

        with col3:
            if st.button("×", key=f"delete_{conv_id}"):

                delete_conversation(conv_id)
                del st.session_state.conversations[conv_id]

                st.session_state.pop(f"editing_{conv_id}", None)

                if st.session_state.active_conversation == conv_id:

                    if st.session_state.conversations:
                        st.session_state.active_conversation = next(
                            iter(st.session_state.conversations)
                        )
                    else:
                        new_id = str(uuid.uuid4())

                        st.session_state.conversations[new_id] = {
                            "title": "Nouvelle conversation",
                            "messages": []
                        }

                        save_conversation(
                            new_id,
                            "Nouvelle conversation",
                            []
                        )

                        st.session_state.active_conversation = new_id

                st.rerun()

        if st.session_state.get(f"editing_{conv_id}", False):

            new_title = st.text_input(
                "Nouveau titre",
                value=conv["title"],
                key=f"title_input_{conv_id}"
            )

            if st.button(
                "Enregistrer",
                key=f"save_title_{conv_id}"
            ):

                if new_title.strip():
                    conv["title"] = new_title.strip()

                    rename_conversation(
                        conv_id,
                        new_title.strip()
                    )

                st.session_state[f"editing_{conv_id}"] = False
                st.rerun()


# ==========================================
# CONVERSATION ACTIVE
# ==========================================

active_id = st.session_state.active_conversation
conversation = st.session_state.conversations[active_id]


# ==========================================
# TITRE ET SLOGAN
# ==========================================

st.markdown("""
<h2 style="color:#12345A; font-weight:800;">
Votre partenaire intelligent pour comprendre,
analyser et maîtriser la fiscalité marocaine.
</h2>

<p style="color:#45627F; font-size:16px;">
Posez vos questions en fiscalité, comptabilité
et réglementation des entreprises au Maroc.
</p>
""", unsafe_allow_html=True)

st.divider()


# ==========================================
# AFFICHAGE DES MESSAGES
# ==========================================

for message in conversation["messages"]:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ==========================================
# SAISIE ET TRAITEMENT DES QUESTIONS
# ==========================================

question = st.chat_input("Posez votre question fiscale...")

if question:

    conversation["messages"].append({
        "role": "user",
        "content": question
    })

    if conversation["title"] == "Nouvelle conversation":
        conversation["title"] = question[:35] + (
            "..." if len(question) > 35 else ""
        )

    save_conversation(
        active_id,
        conversation["title"],
        conversation["messages"]
    )

    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):

        with st.spinner("Analyse des documents en cours..."):

            try:
                rag = get_rag()
                answer = rag.answer_question(question)

            except Exception as error:
                answer = f"Une erreur est survenue : {error}"

        st.markdown(answer)

    conversation["messages"].append({
        "role": "assistant",
        "content": answer
    })

    save_conversation(
        active_id,
        conversation["title"],
        conversation["messages"]
    )
