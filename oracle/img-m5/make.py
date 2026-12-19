# Writes Mistral 5's image oracle cases with mistral-common (pip install mistral-common opencv-python-headless):
# chat.jsonl, requests with images (only their sizes matter) and the ids of their prompts; pixels.jsonl, small PNGs and
# the preprocessed pixels mistral-common makes of them, every `stride` rows and columns of each channel.
# usage: python3 make.py CHECKPOINT_DIR/tekken.json
import base64, io, json, os, sys
import numpy as np
from PIL import Image
from mistral_common.tokens.tokenizers.mistral import MistralTokenizer
from mistral_common.protocol.instruct.request import ChatCompletionRequest
from mistral_common.protocol.instruct.messages import SystemMessage, UserMessage, ImageChunk, TextChunk

here = os.path.dirname(os.path.abspath(__file__))
tok = MistralTokenizer.from_file(sys.argv[1])
img_enc = tok.instruct_tokenizer.image_encoder


def image(w, h, alpha=False, seed=0):
    y, x = np.mgrid[0:h, 0:w]
    rgb = np.stack([(x * 255 // max(w - 1, 1)), (y * 255 // max(h - 1, 1)), (x * y * 7 + seed) % 256], -1)
    if alpha:
        a = ((x + y) * 255 // max(w + h - 2, 1)).astype(np.uint8)
        return Image.fromarray(np.dstack([rgb, a]).astype(np.uint8), 'RGBA')
    return Image.fromarray(rgb.astype(np.uint8), 'RGB')


def grid(w, h):
    return img_enc._image_to_num_tokens(Image.new('RGB', (w, h)))


cases = [
    {'system': 'You see images.', 'effort': 'high',
     'messages': [{'role': 'user', 'content': ['What is this?', {'image': [45, 31]}, 'Be brief.']}]},
    {'system': 'S', 'effort': 'low',
     'messages': [{'role': 'user', 'content': [{'image': [3080, 1000]}, {'image': [28, 29]}, 'Compare them.']}]},
]
with open(os.path.join(here, 'chat.jsonl'), 'w') as out:
    for c in cases:
        msgs = [SystemMessage(content=c['system'])]
        for m in c['messages']:
            chunks = []
            for p in m['content']:
                if isinstance(p, str):
                    chunks.append(TextChunk(text=p))
                else:
                    w, h = p['image']
                    p['cols'], p['rows'] = grid(w, h)
                    chunks.append(ImageChunk(image=Image.new('RGB', (w, h))))
            msgs.append(UserMessage(content=chunks))
        ids = tok.encode_chat_completion(ChatCompletionRequest(messages=msgs, reasoning_effort=c['effort'])).tokens
        out.write(json.dumps(dict(c, tools=[], ids=ids)) + '\n')

with open(os.path.join(here, 'pixels.jsonl'), 'w') as out:
    for w, h, alpha, stride in [(45, 31, True, 3), (70, 33, False, 5), (1600, 40, False, 37)]:
        im = image(w, h, alpha, seed=w)
        buf = io.BytesIO()
        im.save(buf, 'PNG')
        cols, rows = grid(w, h)
        px = img_enc(ImageChunk(image=im)).image  # 3 x rows 28 x cols 28
        assert px.shape == (3, rows * 28, cols * 28), px.shape
        out.write(json.dumps({'png': base64.b64encode(buf.getvalue()).decode(), 'cols': cols, 'rows': rows,
                              'stride': stride,
                              'values': [round(float(v), 5) for v in px[:, ::stride, ::stride].ravel()]}) + '\n')
