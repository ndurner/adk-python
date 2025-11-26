import copy

from google.genai import types

from google.adk.events.event import Event
from google.adk.flows.llm_flows import contents
from google.adk.flows.llm_flows import functions
import base64
import base64


def _make_function_call_event(signature: bytes | None) -> Event:
  part = types.Part(
      function_call=types.FunctionCall(id='fc-1', name='tool'),
      thought_signature=signature,
  )
  return Event(
      invocation_id='inv-1',
      author='assistant_agent',
      content=types.Content(role='model', parts=[part]),
  )


def test_store_and_restore_signatures():
  event = _make_function_call_event(b'signature-bytes')
  functions.store_function_call_signatures(event)

  assert (
      base64.b64decode(event.actions.function_call_signatures['fc-1'])
      == b'signature-bytes'
  )

  content_copy = copy.deepcopy(event.content)
  content_copy.parts[0].thought_signature = None

  contents._restore_function_call_signatures(event, content_copy)

  assert content_copy.parts[0].thought_signature == b'signature-bytes'


def test_get_contents_rehydrates_signatures():
  event = _make_function_call_event(None)
  event.actions.function_call_signatures['fc-1'] = b'sig'

  results = contents._get_contents(None, [event], agent_name='assistant_agent')

  assert results
  assert results[0].parts[0].thought_signature == b'sig'
