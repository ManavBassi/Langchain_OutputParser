from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv
load_dotenv()


llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-8B",
    task="text-generation"
)
model  = ChatHuggingFace(llm=llm)


template1 = PromptTemplate(
    template = 'Write the detailed report on {topic}',
    input_variables = ['topic']
)
template2 = PromptTemplate(
    template = ' write a summary of the following text . /n {text}',
    input_variables = ['text']
)

parser = StrOutputParser()

chain = template1 | model | parser | template2 | model | parser

result = chain.invoke({'topic' : 'AI'})

print(result)