import streamlit as st
import os
import time
from dotenv import load_dotenv
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain_community.vectorstores import Chroma

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# 1. Carrega a chave de API
load_dotenv()

st.set_page_config(page_title="Corretor AI PRO", page_icon="🏙️", layout="wide")
st.title("🏙️ Sistema de Inteligência Imobiliária - PRO")

# 2. Inicializando os Modelos
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0.3)
embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")

if "historico_chat" not in st.session_state:
    st.session_state.historico_chat = []

if "banco_vetorial" not in st.session_state:
    st.session_state.banco_vetorial = None

# Função Blindada (Evita o Erro 429 e recomeça automaticamente se travar)
def criar_banco_vetorial_em_lotes(pedacos, embeddings_model):
    banco = Chroma(embedding_function=embeddings_model)
    # Lote de 15 garante que faremos no máx 90 requisições/minuto (limite é 100)
    tamanho_lote = 15 
    
    barra_progresso = st.progress(0)
    texto_status = st.empty()
    
    total_pedacos = len(pedacos)
    
    for i in range(0, total_pedacos, tamanho_lote):
        lote_atual = pedacos[i:i + tamanho_lote]
        
        texto_status.text(f"Lendo linha por linha... ({min(i + tamanho_lote, total_pedacos)} de {total_pedacos} blocos)")
        
        sucesso = False
        tentativas = 0
        
        # Sistema de repetição caso o Google bloqueie temporariamente
        while not sucesso and tentativas < 3:
            try:
                # Tenta enviar os dados
                banco.add_documents(lote_atual)
                sucesso = True
                
            except Exception as e:
                erro_msg = str(e)
                if "429" in erro_msg or "RESOURCE_EXHAUSTED" in erro_msg:
                    tentativas += 1
                    texto_status.text(f"⚠️ Limite do Google atingido. A IA está respirando por 60 segundos... (Tentativa {tentativas}/3)")
                    time.sleep(60) # Pausa longa forçada para resetar o limite do Google
                else:
                    st.error(f"Erro inesperado: {erro_msg}")
                    raise e # Se for um erro diferente de limite, ele mostra
        
        # Atualiza a barra de progresso
        progresso = min((i + tamanho_lote) / total_pedacos, 1.0)
        barra_progresso.progress(progresso)
        
        # Pausa padrão de segurança entre os lotes
        if i + tamanho_lote < total_pedacos:
            texto_status.text("Pausa de segurança (10s) para evitar bloqueio...")
            time.sleep(10) 
            
    texto_status.empty()
    barra_progresso.empty()
    return banco

# BARRA LATERAL
with st.sidebar:
    st.header("📂 Base de Conhecimento")
    arquivos_upload = st.file_uploader("Suba os Books e Tabelas (PDF)", type="pdf", accept_multiple_files=True)
    
    if st.button("Processar Documentos 🧠") and arquivos_upload:
        with st.spinner("Analisando e juntando os documentos..."):
            
            todos_pedacos_de_texto = []
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1500, chunk_overlap=300)
            
            for arquivo in arquivos_upload:
                temp_path = f"./temp_{arquivo.name}"
                with open(temp_path, "wb") as f:
                    f.write(arquivo.getvalue())
                
                loader = PyPDFLoader(temp_path)
                paginas = loader.load()
                
                pedacos_do_arquivo = text_splitter.split_documents(paginas)
                todos_pedacos_de_texto.extend(pedacos_do_arquivo)
                
                os.remove(temp_path)
            
            st.info(f"O sistema extraiu {len(todos_pedacos_de_texto)} blocos de texto no total. Iniciando memorização blindada...")
            
            st.session_state.banco_vetorial = criar_banco_vetorial_em_lotes(todos_pedacos_de_texto, embeddings)
            st.session_state.historico_chat = []
            
            st.success(f"{len(arquivos_upload)} documento(s) memorizado(s) com sucesso sem travamentos!")

# ÁREA PRINCIPAL
st.write("---")

for mensagem in st.session_state.historico_chat:
    with st.chat_message("user" if isinstance(mensagem, HumanMessage) else "assistant"):
        st.markdown(mensagem.content)

pergunta = st.chat_input("Pergunte algo sobre os empreendimentos...")

if pergunta:
    with st.chat_message("user"):
        st.markdown(pergunta)
    
    st.session_state.historico_chat.append(HumanMessage(content=pergunta))
    
    with st.chat_message("assistant"):
        if st.session_state.banco_vetorial is None:
            st.warning("Por favor, processe os documentos PDF na barra lateral primeiro.")
        else:
            with st.spinner("Buscando a melhor resposta nos documentos..."):
                
                retriever = st.session_state.banco_vetorial.as_retriever(search_kwargs={"k": 6})
                
                template = """Você é um especialista imobiliário focado em atendimento rápido.
                Seja EXTREMAMENTE DIRETO, OBJETIVO e CONCISO.
                NÃO peça desculpas. NÃO faça introduções longas sobre a região. Vá direto ao ponto.
                Responda APENAS com a informação exata solicitada, mantendo um tom de vendas profissional e curto.
                Use APENAS os seguintes fragmentos de contexto recuperados do documento para responder.
                Se você não souber a resposta com base nestes fragmentos, diga simplesmente que não tem essa informação.

                Contexto dos Documentos:
                {context}

                Pergunta do Cliente: {question}
                """
                prompt = ChatPromptTemplate.from_template(template)

                def formatar_docs(docs):
                    return "\n\n".join(doc.page_content for doc in docs)

                rag_chain = (
                    {"context": retriever | formatar_docs, "question": RunnablePassthrough()}
                    | prompt
                    | llm
                    | StrOutputParser()
                )
                
                texto_resposta = rag_chain.invoke(pergunta)
                
                st.markdown(texto_resposta)
                st.session_state.historico_chat.append(AIMessage(content=texto_resposta))
