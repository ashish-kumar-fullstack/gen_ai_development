# from dotenv import load_dotenv
# load_dotenv()

# from langchain_groq import ChatGroq
# from langchain_core.prompts import ChatPromptTemplate
# from langchain_core.output_parsers import StrOutputParser
# import streamlit as st


# llm = ChatGroq(model="openai/gpt-oss-20b")
# output = StrOutputParser()

# prompt = ChatPromptTemplate.from_messages([
#     {"role": "system", "content": "You are a helpful assistant"},
#     {"role": "human", "content": "{input}"},
# ])
# chain = prompt | llm | output
# st.subheader("This is a simple Ai Q&AChat Bot")
# while True:
#     query = input("What is your question ?")
#     if query.lower() in ["exit","quit","bye"]:
#         print("Exiting...  !")
#         break
#     print("User :"+ query)
#     res = llm.invoke( query)
#     print("AI : " + res.content)

# res = chain.invoke(query)
# print(res)

from dotenv import load_dotenv
import streamlit as st
import os

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

# Load environment variables
load_dotenv()

# Check API key
if not os.getenv("GROQ_API_KEY"):
    st.error("Groq API key not found. Check your .env file.")
    st.stop()

# Initialize LLM
llm = ChatGroq(model="openai/gpt-oss-20b")

# Output Parser
output = StrOutputParser()

# Create Chat Prompt Template
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful AI assistant. Answer clearly and simply."),
    MessagesPlaceholder(variable_name="chat_history"),
    ("human", "{input}")
])

# Create Chain
chain = prompt | llm | output

# Streamlit UI
st.set_page_config(
    page_title="AI Q&A Chatbot",
    page_icon="🤖"
)

st.title("🤖 AI Q&A Chatbot")
st.caption("Powered by LangChain + Groq")

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Display previous messages
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# User input
query = st.chat_input("What is your question?")

if query:

    # Display user message
    with st.chat_message("user"):
        st.markdown(query)

    # Generate AI response
    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):

            res = chain.invoke({
                "input": query,
                "chat_history": st.session_state.chat_history
            })

            st.markdown(res)

    # Save conversation
    st.session_state.messages.append({
        "role": "user",
        "content": query
    })

    st.session_state.messages.append({
        "role": "assistant",
        "content": res
    })

    st.session_state.chat_history.extend([
        HumanMessage(content=query),
        AIMessage(content=res)
    ])
