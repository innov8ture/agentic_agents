
from typing import TypedDict,List


class AgentState(TypedDict):
    user_query:str
    audio_url:List[str]
    rag_output:str
    tts_output:str
    



