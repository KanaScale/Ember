"""Qwen3.5 chat formatting is loaded only on a chat request."""
from base64 import b64decode
from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=4)
def template(root):
    from jinja2.sandbox import ImmutableSandboxedEnvironment
    def reject(message):
        raise ValueError(message)
    env = ImmutableSandboxedEnvironment(trim_blocks=True,lstrip_blocks=True)
    env.globals['raise_exception'] = reject
    return env.from_string((Path(root)/'chat_template.jinja').read_text(encoding='utf8'))


def render(root, payload):
    messages = payload.get('messages')
    if not isinstance(messages,list) or not messages or payload.get('tools'):
        raise ValueError('expected a hybrid chat without tools')
    history,images = [],[]
    for msg in messages:
        role,content = msg.get('role'),msg.get('content')
        if role not in ('system','user','assistant') or msg.get('tool_calls'):
            raise ValueError('unsupported hybrid chat role or tool call')
        parts = [dict(type='text',text=content)] if isinstance(content,str) else content
        if not isinstance(parts,list) or not parts:
            raise ValueError('empty chat message')
        text = []
        for part in parts:
            kind = part.get('type')
            if kind=='text':
                value = part['text']
                if not isinstance(value,str) or '<image>' in value:
                    raise ValueError('use image_url parts for images')
                text.append(value)
            elif kind=='image_url' and role=='user':
                header,sep,raw = part['image_url']['url'].partition(',')
                if not sep or header not in ('data:image/png;base64','data:image/jpeg;base64','data:image/webp;base64'):
                    raise ValueError('expected inline PNG, JPEG or WebP image')
                images.append(b64decode(raw,validate=True))
                text.append('<image>')
            else:
                raise ValueError('unsupported hybrid content')
        history.append(dict(role=role,content=''.join(text)))
    prompt = template(root).render(messages=history,add_generation_prompt=True,
                                   enable_thinking=payload.get('enable_thinking',False))
    return prompt,images
