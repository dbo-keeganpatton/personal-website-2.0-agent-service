"""Answer step: a plain LCEL chain, prompt | model | string parser."""

from langchain_core.language_models import BaseChatModel
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import Runnable

from site_agent.prompts import ANSWER_PROMPT


def build_answer_chain(llm: BaseChatModel) -> Runnable:
    return ANSWER_PROMPT | llm | StrOutputParser()
