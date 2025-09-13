from langchain_core.prompts import ChatPromptTemplate


llm_prompt = ChatPromptTemplate(
    [
        ("system", "{system_prompt} \n\n{company_system_prompt}"),
        ("user", """
         This is context from this information you ansewer {context}
         
         user query ={user_query}"""),
    ]
)

