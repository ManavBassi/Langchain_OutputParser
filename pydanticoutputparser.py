from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-8B",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# define pydantic model
class person(BaseModel):
    name : str = Field(description = 'name of the person')
    age : int = Field(description = 'age of the person')
    city : str = Field(description = 'city of the person')

parser = PydanticOutputParser(pydantic_object = person)

template = PromptTemplate(
    template = 'Generate the name, age and city of a fictional {place} person \n {format_instructions}',
    input_variables = ['place'],
    partial_variables = {'format_instructions':parser.get_format_instructions()}
)

chain = template | model | parser

print(chain.invoke({'place':'colombian'}))