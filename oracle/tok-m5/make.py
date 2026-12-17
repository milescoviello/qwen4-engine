# Writes Mistral 5's oracle cases with mistral-common (pip install mistral-common): cases.jsonl, the texts of
# oracle/tok/cases.jsonl with Tekken's ids, and chat.jsonl, the requests below with the ids of their prompts.
# usage: python3 make.py CHECKPOINT_DIR/tekken.json
import json, os, sys
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import (SystemMessage, UserMessage, AssistantMessage, ToolMessage,
                                                         ThinkChunk, TextChunk)
from mistral_common.protocol.instruct.tool_calls import Tool, Function, ToolCall, FunctionCall

here = os.path.dirname(os.path.abspath(__file__))
tok = MistralTokenizer.from_file(sys.argv[1])
tek = tok.instruct_tokenizer.tokenizer
with open(os.path.join(here, '..', 'tok', 'cases.jsonl')) as f, open(os.path.join(here, 'cases.jsonl'), 'w') as out:
    for line in f:
        text = json.loads(line)['text']
        out.write(json.dumps({'text': text, 'ids': tek.encode(text, bos=False, eos=False)}, ensure_ascii=False) + '\n')

bash = {'name': 'Bash', 'description': 'Run a shell command. Output über 30000 chars is cut.',
        'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}, 'timeout': {'type': 'number'}},
                       'required': ['command']}}
read = {'name': 'Read', 'description': 'Read a file', 'parameters': {'type': 'object', 'properties': {
    'file_path': {'type': 'string'}}, 'required': ['file_path']}}
cases = [
    {'system': 'You are a coding agent.', 'effort': 'high', 'tools': [],
     'messages': [{'role': 'user', 'content': 'Hi there!'}]},
    {'system': 'S', 'effort': 'low', 'tools': [bash, read],
     'messages': [{'role': 'user', 'content': 'List the files, then read  README.md\n\n<system-reminder>be brief</system-reminder>'}]},
    {'system': 'You help.', 'effort': 'max', 'tools': [bash],
     'messages': [{'role': 'user', 'content': 'run ls'},
                  {'role': 'assistant', 'reasoning': 'I should run ls.', 'content': 'Running it.',
                   'tool_calls': [{'name': 'Bash', 'arguments': {'command': 'ls -la', 'timeout': 5}}]},
                  {'role': 'tool', 'content': 'a.txt\nb.txt\n'},
                  {'role': 'assistant', 'reasoning': 'Two files.', 'content': 'There are two files: a.txt and b.txt.'},
                  {'role': 'user', 'content': 'read both'},
                  {'role': 'assistant', 'reasoning': '', 'content': '',
                   'tool_calls': [{'name': 'Read', 'arguments': {'file_path': '/tmp/a.txt'}},
                                  {'name': 'Read', 'arguments': {'file_path': '/tmp/b.txt'}}]},
                  {'role': 'tool', 'content': 'alpha'}, {'role': 'tool', 'content': 'béta 日本語'}]},
]

def request(c):
    msgs = [SystemMessage(content=c['system'])] if c['system'] else []
    n, waiting = 0, []
    for m in c['messages']:
        if m['role'] == 'user':
            msgs.append(UserMessage(content=m['content']))
        elif m['role'] == 'assistant':
            chunks = ([ThinkChunk(thinking=m['reasoning'], closed=True)] if m['reasoning'] else [])
            if m['content']:
                chunks.append(TextChunk(text=m['content']))
            calls = []
            for t in m.get('tool_calls', []):
                n += 1
                waiting.append('call%05d' % n)
                calls.append(ToolCall(id='call%05d' % n, function=FunctionCall(name=t['name'], arguments=json.dumps(t['arguments']))))
            msgs.append(AssistantMessage(content=chunks or None, tool_calls=calls or None))
        else:
            msgs.append(ToolMessage(content=m['content'], tool_call_id=waiting.pop(0)))
    tools = [Tool(function=Function(**t)) for t in c['tools']]
    return ChatCompletionRequest(messages=msgs, tools=tools or None, reasoning_effort=c['effort'])

with open(os.path.join(here, 'chat.jsonl'), 'w') as out:
    for c in cases:
        c = dict(c, ids=tok.encode_chat_completion(request(c)).tokens)
        out.write(json.dumps(c, ensure_ascii=False) + '\n')
