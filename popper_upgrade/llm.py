import os

from langchain_openai import ChatOpenAI
from popper.utils import get_llm

GUIDED_TEMPERATURE = 0.7


def ensure_local_llm_api_key(port, api_key="EMPTY"):
    if port is not None:
        os.environ.setdefault("OPENAI_API_KEY", api_key)


def structured_model(llm, port, api_key, schema, guided, temperature=None):
    if not guided:
        options = {} if temperature is None else {"temperature": temperature}
        return get_llm(llm, port=port, api_key=api_key, **options).with_structured_output(schema)
    model = ChatOpenAI(
        model=llm,
        base_url=f"http://127.0.0.1:{port}/v1",
        api_key=api_key or "EMPTY",
        temperature=GUIDED_TEMPERATURE if temperature is None else temperature,
    )
    return model.with_structured_output(schema, method="json_schema")
