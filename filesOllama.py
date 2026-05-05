import os
import logging
from langchain_community.llms import Ollama
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain.chains import RetrievalQA
from langchain_core.runnables import RunnableLambda, RunnablePassthrough
from langchain_community.document_loaders import PyPDFDirectoryLoader
from chromadb.utils.batch_utils import create_batches
from flask import Flask, request
from twilio.twiml.messaging_response import MessagingResponse
#from langchain_ollama import OllamaLLM

app = Flask(__name__)

# Directories
directory= r'C:\Users\adriana.viana\Documents\WHATSAPP + IA GEN\chroma'
file_path=r'C:\Users\adriana.viana\Documents\PDFs'

model=Ollama(model="llama3.1:latest",
            temperature=0.0, 
            top_k=8,
            top_p=0.3,
            tfs_z=0.1,
            repeat_last_n=13,
            num_predict = 256)
             
# Modelo Embedding
embedding_model= HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2",
    model_kwargs={'device':'cpu'}, 
    encode_kwargs={'normalize_embeddings': True}
    )

# Conectar ao chromadb
#vector_store= Chroma(embedding_function=embedding_model, persist_directory=directory)

########################################
# UPLOAD Files
def ingest_files(path):

    #Ler, tratar e armazenar os arquivos
    loader = PyPDFDirectoryLoader(path)
    loader = loader.load()
    
    return loader 

def split_documents_chuncks(loaded):
    # Criar os Chuncks
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=450)
    docs = text_splitter.split_documents(loaded)
    
    return docs


def create_vectordb(doc):
    db = Chroma.from_documents(
        documents=doc,
        embedding=embedding_model,
        collection_name='rag-chroma',        
        persist_directory=directory  
    )
    
    return db

def load_vector_db():
    if os.path.exists(directory):
        vector = Chroma(
            embedding_function=embedding_model,
            collection_name='rag-chroma',
            persist_directory=directory,
        )
        logging.info("Loaded existing vector database.")

    else:
        data = ingest_files(file_path)

        if data is None:
            return None
        
        chuncks = split_documents_chuncks(data)

        vector = create_vectordb(chuncks)

        #vector.persist()

        logging.info("Vector database created and persisted.")

    return vector

###############################
# RAG
prompt_template = """You are a helpful assistant called Darci from Norte Energia and answer the questions from the context in portuguese. 
                    If the answer is not in context, just say I don't know. 
        {context}

        Question: {question}
        """

def create_retriever(vector_db, llm): 
    custom_prompt=PromptTemplate(template=prompt_template, input_variables=['context','question'])

    rag_chain= RetrievalQA.from_chain_type(
        llm=llm,
        chain_type='stuff',
        retriever=vector_db.as_retriever(top_k=5),
        chain_type_kwargs={
            'verbose':True,
            'prompt':custom_prompt}
    )

    return rag_chain


def create_chain(retriever):    
    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = (
        {'context':retriever, 'question': RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )

    return chain

def generate_answer(question):
    vector =  load_vector_db()
                
    retriever = create_retriever(vector, model)

    chain = create_chain(retriever)
    print(chain)
    response = chain.invoke(input=question)

    return response

@app.route('/wa')
def wa():
    return 'A interface está funcionando OK! ✅🤖'

@app.route('/bot', methods=['POST'])
def bot():
    print('Estou em \bot')
    incoming_message=request.values.get('Body', '').lower()

    answer= generate_answer(incoming_message)
    print(answer)
    bot_response = MessagingResponse()
    
    msg=bot_response.message()
    msg.body(answer)

    return str(bot_response)


#Configurar o Ngrok para expor o server para internet*

if __name__=='__main__':
    app.run(host='0.0.0.0', port=5000)


#Use ngok http 5000