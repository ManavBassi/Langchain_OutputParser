from langchain_huggingface import ChatHuggingFace, HuggingFaceEndpoint
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate
from langchain_classic.output_parsers import StructuredOutputParser, ResponseSchema

load_dotenv()

# Define the model
llm = HuggingFaceEndpoint(
    repo_id="Qwen/Qwen3-8B",
    task="text-generation"
)

model = ChatHuggingFace(llm=llm)

# Define the response schema
response_schema = [
    ResponseSchema(name="fact1", description="Fact 1 about the topic"),
    ResponseSchema(name="fact2", description="Fact 2 about the topic"),
    ResponseSchema(name="fact3", description="Fact 3 about the topic"),
    ResponseSchema(name="fact4", description="Fact 4 about the topic")
]

# Create the structured output parser
parser = StructuredOutputParser.from_response_schemas(response_schema)

# Create the prompt template
prompt = PromptTemplate(
    template="Give four facts about {text}\n{format_instructions}",
    input_variables=["text"],
    partial_variables={"format_instructions": parser.get_format_instructions()}
)

# Create the chain
chain = prompt | model | parser

# Invoke the chain
result = chain.invoke({"text": "porn"})

# Print the result
print(result)